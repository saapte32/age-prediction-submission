# Quick Start Guide

## Installation (2 minutes)  with venv or conda

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Training (15-20 minutes)

```bash
bash scripts/train.sh
```

## Testing

```bash
# Single image
python src/test_tinivit.py --ckpt models/best.pt --img test.jpg

# Validation set
bash scripts/evaluate.sh
```

## Expected Output

```
Validation Results (2996 images)
  MAE: 3.64 years
  Accuracy ±5 years: 0.738 (73.8%)
```

Done! 🎉
