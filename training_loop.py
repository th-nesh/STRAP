import numpy as np
import torch

from models.model_builder import Build_Model
from trainer import Trainer, count_parameters, freeze_backbone
from utils.utils_misc import construct_class_by_name


def training_loop(rank, config):
    torch.cuda.set_device(rank)
    config.device = torch.device('cuda', rank) if torch.cuda.is_available() else torch.device('cpu')

    np.random.seed(config.random_seed * config.gpus + rank)
    torch.manual_seed(config.random_seed * config.gpus + rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    train_dataset = construct_class_by_name(**config.data.train)
    val_dataset = construct_class_by_name(**config.data.val)
    if rank == 0:
        print(f'Training videos:   {len(train_dataset)}')
        print(f'Validation videos: {len(val_dataset)}')
        print(f'Classes:           {config.num_classes}')

    model = Build_Model(backbone=config.model.backbone, cls_head=config.model.cls_head)
    freeze_backbone(model)

    # Every rank builds the same pretrained backbone; broadcast the freshly
    # initialised adapters/head from rank 0 so that all replicas start identical.
    if config.gpus > 1:
        model.to(config.device)
        for tensor in list(model.parameters()) + list(model.buffers()):
            if tensor.numel() > 0:
                torch.distributed.broadcast(tensor.data, src=0)

    if rank == 0:
        total, trainable, adapters = count_parameters(model)
        print(f'Parameters: total {total / 1e6:.2f}M | trainable {trainable / 1e6:.2f}M '
              f'| adapters {adapters / 1e6:.2f}M')

    Trainer(train_dataset=train_dataset, val_dataset=val_dataset,
            model=model, config=config, rank=rank).train()

    if config.gpus > 1:
        torch.distributed.destroy_process_group()
