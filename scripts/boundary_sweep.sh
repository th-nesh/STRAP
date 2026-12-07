#!/usr/bin/env bash
# Sweep the spatial/temporal boundary (Fig. 4 of the paper): the first B layers
# receive spatial adapters and the remaining layers temporal adapters.
#
# Usage: bash scripts/boundary_sweep.sh CONFIG ADAPTER [NUM_GPUS]
#   e.g. bash scripts/boundary_sweep.sh configs/dinov2/ikea_asm.py frame2freq 4
set -euo pipefail
CONFIG=$1
ADAPTER=$2
GPUS=${3:-4}

for B in 2 4 6 8 10; do
  python main.py "${CONFIG}" --adapter "${ADAPTER}" --placement strap \
      --strap-boundary "${B}" --gpus "${GPUS}" --work-dir work_dirs/boundary_sweep
done
