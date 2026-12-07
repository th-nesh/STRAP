import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from utils.utils_misc import construct_class_by_name


def format_input(data):
    """Drop the singleton clip dimension produced by FormatShape('NCTHW') with num_clips=1.

    DINOv2 inputs are (B, T, C, H, W); CLIP inputs are (B, C, T, H, W).
    """
    if data.dim() == 6 and data.size(1) == 1:
        data = data.squeeze(1)
    return data


def freeze_backbone(model):
    """Train only the adapters and the classification head."""
    for name, param in model.named_parameters():
        param.requires_grad = ('adapter' in name) or name.startswith('cls_head')


def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    adapters = sum(p.numel() for n, p in model.named_parameters()
                   if p.requires_grad and 'adapter' in n)
    total = sum(p.numel() for p in model.parameters())
    return total, trainable, adapters


class Trainer:
    def __init__(self, train_dataset, val_dataset, model, config, rank):
        self.config = config
        self.rank = rank
        self.device = config.device
        self.num_epochs = config.total_epochs
        self.start_epoch = 0
        self.distributed = config.gpus > 1
        self.save_checkpoint_path = os.path.join(config.run_dir, 'checkpoint')
        self.last_checkpoint_paths = []

        model.to(self.device)
        data_cfg = config.data
        if self.distributed:
            self.model = DDP(model, device_ids=[rank], output_device=rank)
            train_sampler = DistributedSampler(train_dataset)
            val_sampler = DistributedSampler(val_dataset, shuffle=False)
        else:
            self.model = model
            train_sampler = val_sampler = None
        self.train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=data_cfg.videos_per_gpu,
            num_workers=data_cfg.workers_per_gpu,
            pin_memory=True,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            drop_last=True)
        self.val_dataloader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=data_cfg.val_dataloader.videos_per_gpu,
            num_workers=data_cfg.val_dataloader.workers_per_gpu,
            pin_memory=True,
            shuffle=False,
            sampler=val_sampler,
            drop_last=False)

        self.optimizer = self._build_optimizer(**config.optimizer)
        self.loss_function = construct_class_by_name(**config.loss)
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self.lr_func)

        self.wandb = None
        if rank == 0 and config.get('wandb', False):
            import wandb
            wandb.init(config=dict(config), name=os.path.basename(config.run_dir))
            self.wandb = wandb

    # ------------------------------------------------------------------ optim
    def _build_optimizer(self, paramwise_cfg=None, **opt_kwargs):
        """AdamW with per-parameter weight-decay multipliers (``paramwise_cfg.custom_keys``)."""
        if not paramwise_cfg:
            return construct_class_by_name(self.model.parameters(), **opt_kwargs)
        custom_keys = paramwise_cfg.get('custom_keys', {})
        # Longer keys take precedence (sorted alphabetically, then by length).
        keys = sorted(sorted(custom_keys.keys()), key=len, reverse=True)
        groups = []
        for name, param in self.model.named_parameters():
            decay_mult = 1.0
            for key in keys:
                if key in name:
                    decay_mult = custom_keys[key].get('decay_mult', 1.0)
            groups.append({'params': [param],
                           'lr': opt_kwargs['lr'],
                           'weight_decay': opt_kwargs['weight_decay'] * decay_mult})
        return construct_class_by_name(groups, **opt_kwargs)

    def lr_func(self, step):
        """Linear warm-up followed by cosine decay to ``eta_min`` (stepped every iteration)."""
        epoch = step / len(self.train_dataloader)
        warmup = self.config.warmup_epochs
        if epoch < warmup:
            return epoch / warmup
        min_lr_ratio = self.config.get('eta_min', 0.0) / self.config.optimizer.lr
        cosine = 0.5 + 0.5 * math.cos((epoch - warmup) / (self.num_epochs - warmup) * math.pi)
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    # ------------------------------------------------------------------ steps
    def train_step(self, inputs, targets):
        self.model.train()
        self.optimizer.zero_grad()
        outputs = self.model(format_input(inputs).to(self.device))
        loss = self.loss_function(outputs, targets.to(self.device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.lr_scheduler.step()
        return loss.item(), outputs.argmax(1).cpu().numpy(), targets.argmax(1).numpy()

    @torch.no_grad()
    def val_step(self, inputs, targets):
        self.model.eval()
        outputs = self.model(format_input(inputs).to(self.device))
        loss = self.loss_function(outputs, targets.to(self.device))
        return loss.item(), outputs.argmax(1).cpu().numpy(), targets.argmax(1).numpy()

    def _gather(self, loss_sum, n_batches, preds, targets):
        """Combine validation results of all ranks."""
        if not self.distributed:
            return loss_sum / max(n_batches, 1), preds, targets
        stats = torch.tensor([loss_sum, n_batches], dtype=torch.float64, device=self.device)
        dist.all_reduce(stats)
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, (preds, targets))
        preds = np.concatenate([g[0] for g in gathered])
        targets = np.concatenate([g[1] for g in gathered])
        return (stats[0] / stats[1].clamp(min=1)).item(), preds, targets

    # ------------------------------------------------------------- checkpoint
    def _state(self, epoch):
        model = self.model.module if self.distributed else self.model
        return {'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.lr_scheduler.state_dict(),
                'config': self.config}

    def save(self, epoch, filename):
        os.makedirs(self.save_checkpoint_path, exist_ok=True)
        path = os.path.join(self.save_checkpoint_path, filename)
        torch.save(self._state(epoch), path)
        return path

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        model = self.model.module if self.distributed else self.model
        model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            self.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1

    # ------------------------------------------------------------------- loop
    def train(self):
        if self.config.get('resume_from'):
            self.load_checkpoint(self.config.resume_from)
            if self.rank == 0:
                print(f'Resuming training from epoch {self.start_epoch}')

        best_val_loss = float('inf')
        best_val_bal_acc = 0.0
        epoch = self.start_epoch
        for epoch in range(self.start_epoch, self.num_epochs):
            start_time = time.time()
            if self.distributed:
                self.train_dataloader.sampler.set_epoch(epoch)

            train_loss, train_preds, train_targets = 0.0, [], []
            for data, label in tqdm(self.train_dataloader, disable=self.rank != 0):
                loss, pred, target = self.train_step(data, label)
                train_loss += loss
                train_preds.extend(pred)
                train_targets.extend(target)
            train_loss /= len(self.train_dataloader)

            val_loss, val_preds, val_targets = 0.0, [], []
            for data, label in tqdm(self.val_dataloader, disable=self.rank != 0):
                loss, pred, target = self.val_step(data, label)
                val_loss += loss
                val_preds.extend(pred)
                val_targets.extend(target)
            val_loss, val_preds, val_targets = self._gather(
                val_loss, len(self.val_dataloader), np.asarray(val_preds), np.asarray(val_targets))
            epoch_time = time.time() - start_time

            if self.rank != 0:
                continue

            metrics = {
                'Epoch': epoch,
                'Train Loss': train_loss,
                'Train Accuracy': accuracy_score(train_targets, train_preds) * 100,
                'Val Loss': val_loss,
                'Val Accuracy': accuracy_score(val_targets, val_preds) * 100,
                'Val Balanced Accuracy': balanced_accuracy_score(val_targets, val_preds) * 100,
            }
            if self.wandb is not None:
                self.wandb.log(metrics, step=epoch)
            print(f"Epoch {epoch + 1}/{self.num_epochs} | "
                  + ' | '.join(f'{k}: {v:.4f}' for k, v in metrics.items() if k != 'Epoch')
                  + f' | Time: {epoch_time:.1f}s')

            # best.pt: lowest validation loss (used for the reported test results)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print('New best validation loss, saving best.pt')
                self.save(epoch, 'best.pt')
            # best_acc.pt: highest validation balanced accuracy
            if metrics['Val Balanced Accuracy'] > best_val_bal_acc:
                best_val_bal_acc = metrics['Val Balanced Accuracy']
                print('New best validation balanced accuracy, saving best_acc.pt')
                self.save(epoch, 'best_acc.pt')
            # rolling checkpoint every 5 epochs (only the most recent one is kept)
            if epoch % 5 == 0:
                self.last_checkpoint_paths.append(self.save(epoch, f'checkpoint_epoch_{epoch}.pt'))
                if len(self.last_checkpoint_paths) > 1:
                    os.remove(self.last_checkpoint_paths.pop(0))

        if self.rank == 0:
            self.save(epoch, 'last.pt')
            print(f'Training complete after {self.num_epochs} epochs.')
