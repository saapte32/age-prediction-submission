#!/bin/bash
set -e

if [ ! -f ./models/best.pt ]; then
    echo "Error: Model not found!"
    exit 1
fi

echo "Evaluating..."
python src/test_tinivit.py \
  --ckpt ./models/best.pt \
  --data_path ./dataset \
  --val_frac 0.1 \
  --seed 42
