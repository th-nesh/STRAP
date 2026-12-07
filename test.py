"""Evaluate a trained checkpoint on the test split.

Each test video is sampled as ``num_clips`` clips (see ``test_pipeline`` in the
config); the logits of the clips are averaged.

Example:
    python test.py configs/dinov2/ikea_asm.py --adapter frame2freq --placement strap \
        --checkpoint work_dirs/00000-dinov2-IKEA_ASM-frame2freq_6S-6T/checkpoint/best.pt
"""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, top_k_accuracy_score
from tqdm import tqdm

from main import load_config
from models.model_builder import Build_Model
from utils.config import DictAction
from utils.placement import add_placement_args
from utils.utils_misc import construct_class_by_name


def parse_args():
    parser = argparse.ArgumentParser(description='Test a STRAP model')
    parser.add_argument('config', help='config file path')
    parser.add_argument('--checkpoint', required=True, help='checkpoint (.pt) written by main.py')
    parser.add_argument('--output', default=None, help='optional JSON file for metrics and predictions')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction, default=None)
    add_placement_args(parser)
    return parser.parse_args()


def split_clips(data, num_clips, clip_len):
    """Return a list of ``num_clips`` model inputs from one test batch.

    DINOv2 (FormatShape 'NCHW'):  (B, num_clips * T, C, H, W) -> num_clips x (B, T, C, H, W)
    CLIP   (FormatShape 'NCTHW'): (B, num_clips, C, T, H, W)  -> num_clips x (B, C, T, H, W)
    """
    if data.dim() == 6:
        return [data[:, i] for i in range(data.size(1))]
    if num_clips == 1:
        return [data]
    assert data.size(1) == num_clips * clip_len, data.shape
    return list(data.split(clip_len, dim=1))


@torch.no_grad()
def main():
    args = parse_args()
    config = load_config(args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = Build_Model(backbone=config.model.backbone, cls_head=config.model.cls_head)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    sampler = next(t for t in config.data.test.pipeline if 'SampleFrames' in t['class_name'])
    num_clips, clip_len = sampler['num_clips'], sampler['clip_len']

    dataset = construct_class_by_name(**config.data.test)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.data.test_dataloader.videos_per_gpu,
        num_workers=config.data.test_dataloader.workers_per_gpu,
        pin_memory=True, shuffle=False, drop_last=False)
    print(f'Test videos: {len(dataset)} | clips per video: {num_clips}')

    logits, targets = [], []
    for data, label in tqdm(loader):
        clips = split_clips(data, num_clips, clip_len)
        out = torch.stack([model(c.to(device)) for c in clips]).mean(0)
        logits.append(out.float().cpu())
        targets.append(label.argmax(1))
    logits = torch.cat(logits).numpy()
    targets = torch.cat(targets).numpy()
    preds = logits.argmax(1)

    metrics = {
        'top1_accuracy': accuracy_score(targets, preds) * 100,
        'mean_class_accuracy': balanced_accuracy_score(targets, preds) * 100,
        'top5_accuracy': top_k_accuracy_score(
            targets, logits, k=5, labels=np.arange(config.num_classes)) * 100,
    }
    print(json.dumps(metrics, indent=2))
    if args.output:
        with open(args.output, 'w') as f:
            json.dump({'metrics': metrics, 'predictions': preds.tolist(),
                       'targets': targets.tolist()}, f)


if __name__ == '__main__':
    main()
