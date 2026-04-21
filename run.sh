#!/usr/bin/env bash
set -euo pipefail

python src/train_cv.py \
  --csv_path BBBP.csv \
  --output_dir outputs \
  --model all \
  --num_folds 5 \
  --epochs 20 \
  --seed 42
