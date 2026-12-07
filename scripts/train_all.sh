#!/usr/bin/env bash
# Train uniform and STRAP placement for every backbone / dataset / temporal adapter
# (Table 1 of the paper), then evaluate the best-validation-loss checkpoint.
#
# Usage: bash scripts/train_all.sh [NUM_GPUS]
set -euo pipefail
GPUS=${1:-4}
WORK_DIR=work_dirs

for BACKBONE in dinov2 clip; do
  for DATASET in drive_and_act ikea_asm hri30; do
    for ADAPTER in st_adapter frame2freq m2clip; do
      for PLACEMENT in uniform strap; do
        CONFIG=configs/${BACKBONE}/${DATASET}.py
        python main.py "${CONFIG}" --adapter "${ADAPTER}" --placement "${PLACEMENT}" \
            --gpus "${GPUS}" --work-dir "${WORK_DIR}"
        RUN_DIR=$(ls -d "${WORK_DIR}"/*-"${BACKBONE}"-* | sort | tail -n 1)
        python test.py "${CONFIG}" --adapter "${ADAPTER}" --placement "${PLACEMENT}" \
            --checkpoint "${RUN_DIR}/checkpoint/best.pt" --output "${RUN_DIR}/test_results.json"
      done
    done
  done
done
