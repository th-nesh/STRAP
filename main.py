"""Train a frozen image backbone with STRAP (or uniform) adapter placement.

Example:
    python main.py configs/dinov2/ikea_asm.py --adapter frame2freq --placement strap --gpus 4
"""
import argparse
import json
import os
import re
import tempfile
import warnings

import torch

from utils.config import Config, DictAction
from utils.placement import add_placement_args, apply_placement
from utils.utils_misc import Logger, to_easydict


def parse_args():
    parser = argparse.ArgumentParser(description='Train STRAP adapters')
    parser.add_argument('config', help='config file path')
    parser.add_argument('--work-dir', default='./work_dirs', help='directory for logs and checkpoints')
    parser.add_argument('--resume-from', default=None, help='checkpoint to resume training from')
    parser.add_argument('--gpus', type=int, default=1, help='number of GPUs (one process per GPU)')
    parser.add_argument('--random-seed', type=int, default=100)
    parser.add_argument('--wandb', action='store_true', help='log metrics to Weights & Biases')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction, default=None,
                        help='override config entries, e.g. data.videos_per_gpu=2')
    add_placement_args(parser)
    return parser.parse_args()


def load_config(args):
    """Load the config file, apply CLI overrides and adapter placement."""
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    config = to_easydict(cfg._cfg_dict.to_dict())
    config.placement_tag = apply_placement(config, args)
    return config


def subprocess_fn(rank, config, temp_dir):
    Logger(file_name=os.path.join(config.run_dir, 'log.txt'), file_mode='a', should_flush=True)
    if config.gpus > 1:
        init_file = os.path.abspath(os.path.join(temp_dir, '.torch_distributed_init'))
        torch.distributed.init_process_group(
            backend='nccl', init_method=f'file://{init_file}', rank=rank, world_size=config.gpus)
    import training_loop
    training_loop.training_loop(rank=rank, config=config)


def main():
    args = parse_args()
    config = load_config(args)
    config.gpus = args.gpus
    config.random_seed = args.random_seed
    config.resume_from = args.resume_from
    config.wandb = args.wandb

    # Output directory: <work_dir>/<NNNNN>-<backbone>-<dataset>-<adapter>_<nS>-<nT>
    os.makedirs(args.work_dir, exist_ok=True)
    prev_ids = [re.match(r'^\d+', x) for x in os.listdir(args.work_dir)]
    run_id = max([int(m.group()) for m in prev_ids if m is not None], default=-1) + 1
    desc = f'{config.backbone_name}-{config.dataset_name}-{config.placement_tag}'
    config.run_dir = os.path.join(args.work_dir, f'{run_id:05d}-{desc}')
    os.makedirs(config.run_dir)
    with open(os.path.join(config.run_dir, 'training_options.json'), 'wt') as f:
        json.dump(config, f, indent=2)

    print(json.dumps(config.model.backbone, indent=2))
    print(f'Output directory: {config.run_dir}')
    print(f'Placement:        {config.placement_tag}')
    print(f'Number of GPUs:   {config.gpus}')
    print(f'Batch size:       {config.data.videos_per_gpu * config.gpus} clips')

    if config.gpus > 1 and not torch.distributed.is_available():
        warnings.warn('torch.distributed is not available, training on a single GPU.')
        config.gpus = 1

    torch.multiprocessing.set_start_method('spawn')
    with tempfile.TemporaryDirectory() as temp_dir:
        if config.gpus == 1:
            subprocess_fn(rank=0, config=config, temp_dir=temp_dir)
        else:
            torch.multiprocessing.spawn(fn=subprocess_fn, args=(config, temp_dir), nprocs=config.gpus)


if __name__ == '__main__':
    main()
