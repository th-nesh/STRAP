# [NeurIPS 2026] Not All Layers Are Equal in Image-to-Video Transfer


This repo is the official implementation of [Not All Layers Are Equal in Image-to-Video Transfer](https://openreview.net/pdf?id=L509wfhr0h) at Advances in Neural Information Processing Systems 2026, Sydney, Australia.

```
@inproceedings{
ponbagavathi2026not,
title={Not All Layers Are Equal in Image-to-Video Transfer},
author={Thinesh Thiyakesan Ponbagavathi and Constantin Seibold and Alina Roitberg},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=L509wfhr0h}
}
```

## Overview

![STRAP adapter placement](./images/STRAP_overview.png)

Existing image-to-video adapters insert the same temporal adapter into every layer of a frozen image backbone. **STRAP** (SensiTivity-guided LayeR-wise Adapter Placement) instead places **spatial adapters in the early layers** and **temporal adapters only after a boundary layer**, derived from the temporal sensitivity of a paradigm-matched video model. STRAP does not introduce a new adapter: the temporal module of each base method is kept unchanged, only *where* it is inserted changes.

| Backbone | Boundary (from the paper) | Placement |
|----------|---------------------------|-----------|
| DINOv2-B/14 | 6 (derived from VideoMAE-B) | layers 1-6 spatial, 7-12 temporal (6S/6T) |
| CLIP-ViT-B/16 | 4 (derived from ViCLIP-B) | layers 1-4 spatial, 5-12 temporal (4S/8T) |

The boundaries are the values reported in the paper and are stored as `strap_boundary` in [`configs/_base_/`](configs/_base_/). The code for the sensitivity analysis is not part of this release yet.

STRAP is combined with three temporal adapters, selected with `--adapter`:

| `--adapter` | Method | Temporal module |
|-------------|--------|-----------------|
| `st_adapter` | [ST-Adapter](https://github.com/linziyi96/st-adapter) | depth-wise 3D convolution |
| `frame2freq` | [Frame2Freq](https://github.com/th-nesh/Frame2Freq) | temporal convolution + multi-scale temporal FFT convolution |
| `m2clip` | [M2-CLIP](https://github.com/sallymmx/m2clip) | temporal 1D convolution + temporal-difference branch |

The spatial adapter is an AdaptFormer-style bottleneck (width 64, scale 0.1).

This repository covers the fine-grained benchmarks **Drive&Act**, **IKEA-ASM** and **HRI-30**. For the experiments on **Kinetics-400**, **Something-Something V2** and **Diving48**, we use our CVPR 2026 repository [Frame2Freq](https://github.com/th-nesh/Frame2Freq).

## Environment

Create a virtual environment with **Python 3.11**, then install dependencies from [`requirements.txt`](requirements.txt).

```bash
python3.11 -m venv strap_env
source strap_env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper, with PyTorch built for CUDA 12.4 (`torch==2.5.1`, `torchvision==0.20.1`); the PyTorch wheel index is already included in the file.

Verify the setup:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**Notes:**
- A CUDA **12.4**-compatible GPU and NVIDIA driver are required for training.
- For Blackwell GPUs (e.g. B200), install a CUDA 12.8 build of PyTorch instead: `pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128`.
- If `decord` fails to install, ensure FFmpeg development libraries are available on your system and retry. `decord` provides no pre-built wheels for ARM (aarch64) machines; there it has to be built from source.

## Configuration

Each backbone and dataset has its own config file in [`configs/`](configs/):

```
configs/
├── _base_/
│   ├── dinov2_b14.py        # DINOv2-B/14 backbone, adapter widths, strap_boundary = 6
│   └── clip_b16.py          # CLIP-ViT-B/16 backbone, adapter widths, strap_boundary = 4
├── dinov2/
│   ├── drive_and_act.py     # data paths, pipelines, learning rate, batch size, schedule
│   ├── ikea_asm.py
│   └── hri30.py
└── clip/
    ├── drive_and_act.py
    ├── ikea_asm.py
    └── hri30.py
```

Please modify the data paths at the top of the dataset configs before running the models. Any config value can also be overridden from the command line with `--cfg-options`, e.g. `--cfg-options data.videos_per_gpu=4`.

## Dataset preparation

We evaluate on [Drive&Act](https://driveandact.com/), [IKEA-ASM](https://ikeaasm.github.io/) and [HRI-30](https://zenodo.org/records/5833411). Videos are decoded on the fly, so no frame extraction is needed.

For **Drive&Act** and **IKEA-ASM**, each line of the data list describes one action segment:

```
<video_1> <start_frame_1> <end_frame_1> <label_1>
<video_2> <start_frame_2> <end_frame_2> <label_2>
...
<video_N> <start_frame_N> <end_frame_N> <label_N>
```

where `<label_i>` is an integer between $0$ and $M-1$ and $M$ is the number of classes.

For **HRI-30**, each line describes one trimmed video:

```
<video_1> <label_1>
...
<video_N> <label_N>
```

where `<label_i>` is an integer between $1$ and $M$.

In each dataset config, set the following fields:

* `data_root`: the root directory which the video paths in the data lists are relative to.

* `ann_file_train`, `ann_file_val`, `ann_file_test`: the paths to the training, validation and test lists.

The configs use split 0 of Drive&Act (Kinect colour view), view 2 of IKEA-ASM and subject split 0 of HRI-30.

| Dataset | Classes | Default `data_root` | Default lists |
|---------|---------|---------------------|---------------|
| Drive&Act | 34 | `data/drive_and_act` | `data/drive_and_act/kinect_color/split_0/{train,val,test}_annotations.txt` |
| IKEA-ASM | 33 | `data/IKEA_ASM/ANU_ikea_dataset_video` | `data/IKEA_ASM/annotations/view_2/{train,val,test}_annotations.txt` |
| HRI-30 | 30 | `data/HRI30/videos` | `data/HRI30/annotations/{train,val,test}_annotations_subject_split_0.txt` |

## Backbone preparation

The pretrained backbones are downloaded automatically on first use: DINOv2-B/14 from [Hugging Face](https://huggingface.co/facebook/dinov2-base) (`facebook/dinov2-base`) and CLIP-ViT-B/16 from the [official CLIP release](https://github.com/openai/CLIP). To use a local copy, set `pretrained` in [`configs/_base_/`](configs/_base_/) to the checkpoint path.

## Run the models

Training uses one process per GPU. Only the adapters and the linear classifier are trained; the backbone stays frozen.

```bash
# STRAP placement (6S/6T) with Frame2Freq adapters on IKEA-ASM, DINOv2 backbone, 4 GPUs
python main.py configs/dinov2/ikea_asm.py --adapter frame2freq --placement strap --gpus 4

# Uniform placement baseline (temporal adapters in all 12 layers)
python main.py configs/dinov2/ikea_asm.py --adapter frame2freq --placement uniform --gpus 4

# STRAP placement (4S/8T) with M2-CLIP adapters on HRI-30, CLIP backbone
python main.py configs/clip/hri30.py --adapter m2clip --placement strap --gpus 4
```

The placement is controlled with the following arguments:

| Argument | Description |
|----------|-------------|
| `--placement strap` | spatial adapters before the boundary, temporal adapters after it |
| `--placement uniform` | temporal adapters in every layer, no spatial adapters |
| `--strap-boundary B` | use a different boundary (see [`scripts/boundary_sweep.sh`](scripts/boundary_sweep.sh)) |
| `--spatial-layers S-E`, `--temporal-layers S-E` | custom inclusive ranges of 0-indexed layers, or `none` |

Every run writes its resolved config, log and checkpoints to `work_dirs/<id>-<backbone>-<dataset>-<adapter>_<nS>-<nT>/`. The checkpoint with the lowest validation loss is saved as `checkpoint/best.pt`. Add `--resume-from <checkpoint>` to resume training and `--wandb` to log to Weights & Biases. For a detailed description of the command line arguments see the help message of `main.py`.

All models are trained for 60 epochs with AdamW, 1 warm-up epoch and cosine decay, using 16 frames at 224×224. The learning rates are set in the dataset configs and assume the per-GPU batch sizes given there.

To evaluate a checkpoint on the test set, pass the same config and placement arguments:

```bash
python test.py configs/dinov2/ikea_asm.py --adapter frame2freq --placement strap \
    --checkpoint work_dirs/00000-dinov2-IKEA_ASM-frame2freq_6S-6T/checkpoint/best.pt
```

Drive&Act and IKEA-ASM are evaluated with 3 clips per segment, HRI-30 with 1 clip. The script reports top-1, mean-class and top-5 accuracy.

We provide a preset script, [`scripts/train_all.sh`](scripts/train_all.sh), that trains and evaluates uniform and STRAP placement for all backbones, datasets and adapters.

## Acknowledgements

The adapter and CLIP model implementations are modified from [ST-Adapter](https://github.com/linziyi96/st-adapter), [Frame2Freq](https://github.com/th-nesh/Frame2Freq), [M2-CLIP](https://github.com/sallymmx/m2clip), the [CLIP official repo](https://github.com/openai/CLIP), [DINOv2](https://github.com/facebookresearch/dinov2) and [AdaptFormer](https://github.com/ShoufaChen/AdaptFormer). The video pipeline and config system are adapted from [MMAction2](https://github.com/open-mmlab/mmaction2) and [MMCV](https://github.com/open-mmlab/mmcv). Thanks for their awesome works!
