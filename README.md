# Age Prediction from Facial Images

Lightweight deep learning model for age prediction (20-50 years) optimized for mobile deployment.

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Train
bash scripts/train.sh

# Evaluate
bash scripts/evaluate.sh
```

## Features

- **Model**: TinyViT-5M + CORAL ordinal regression
- **Performance**: MAE 3.64 years, Accuracy ±5: 73.8%


## Dataset Structure

```
dataset/
├── 20/  # Images of 20-year-olds
├── 21/
...
└── 50/
```

## Results

| Metric | Value |
|--------|-------|
| MAE | 3.64 years |
| Acc ±5 | 73.8% |


## Documentation

- **Training**: See `src/tinivit_age_coral.py`
- **Evaluation**: See `src/test_tinivit.py`
- **Details**: See `REPORT.md` (create from full artifacts)

## Citation

```
@misc{age_prediction_2025,
  title={Age Prediction using TinyViT and CORAL},
  year={2025}
}
```
