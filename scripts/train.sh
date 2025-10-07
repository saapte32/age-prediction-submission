#!/bin/bash
set -e

echo "Starting training..."
python src/tinivit_age_coral.py \
  --data_path ./dataset \
  --from_folders \
  --min_age 20 --max_age 50 \
  --img_size 224 \
  --batch_size 64 \
  --epochs 30 \
  --output_dir ./models \
  --seed 42

echo "Training complete!"
