"""
TinyViT Age Estimation - Evaluation Script
===========================================
Evaluate trained model on single images or validation set.

Usage:
------
# Single image prediction
python test_tinivit.py \
  --ckpt ./tinivit_age/best.pt \
  --img /path/to/face.jpg

# Evaluate on validation split
python test_tinivit.py \
  --ckpt ./tinivit_age/best.pt \
  --data_path /path/to/dataset \
  --val_frac 0.1 --seed 42

Features:
---------
- Loads best checkpoint from training
- Single image inference with predicted age
- Full validation set evaluation with MAE and Acc±5
- Reproduces exact train/val split using same seed
"""

import os
import argparse
import tempfile
import zipfile
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

try:
    import timm
except ImportError:
    raise SystemExit("Please install timm: pip install timm")


# ============================================================================
# Dataset Utilities
# ============================================================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    """Data sample with path, age, and split."""
    path: str
    age: int
    split: str


def resolve_data_path(path: str) -> str:
    """Extract ZIP if needed, otherwise return directory path."""
    if path is None:
        return None
    if os.path.isdir(path):
        return os.path.abspath(path)
    if path.lower().endswith('.zip'):
        tmpdir = tempfile.mkdtemp(prefix="age_eval_")
        print(f"Extracting ZIP to: {tmpdir}")
        with zipfile.ZipFile(path, 'r') as z:
            z.extractall(tmpdir)
        return tmpdir
    raise FileNotFoundError(f"{path} is neither a directory nor a zip file")


def scan_age_folders(root: str,
                      val_frac: float = 0.1,
                      seed: int = 42,
                      min_age: int = None,
                      max_age: int = None) -> Tuple[List[Sample], int, int]:
    """
    Scan folder-per-age dataset structure.
    
    This function reproduces the exact same split as during training
    when using the same seed and val_frac.
    """
    records: List[Tuple[str, int]] = []
    
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        
        try:
            age = int(name)
        except ValueError:
            continue
        
        if min_age is not None and age < min_age:
            continue
        if max_age is not None and age > max_age:
            continue
        
        for fn in os.listdir(d):
            if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                records.append((os.path.join(d, fn), age))
    
    if not records:
        raise ValueError("No images found in dataset")
    
    # Stratified split (same as training)
    rng = np.random.default_rng(seed)
    samples: List[Sample] = []
    ages = sorted({age for _, age in records})
    
    for a in ages:
        paths = [p for (p, age) in records if age == a]
        idx = np.arange(len(paths))
        rng.shuffle(idx)
        n_val = max(1, int(round(len(paths) * val_frac)))
        val_idx = set(idx[:n_val].tolist())
        
        for i, p in enumerate(paths):
            split = 'val' if i in val_idx else 'train'
            samples.append(Sample(path=p, age=a, split=split))
    
    min_a = min(ages) if min_age is None else min_age
    max_a = max(ages) if max_age is None else max_age
    
    return samples, min_a, max_a


# ============================================================================
# CORAL Utilities
# ============================================================================

def coral_targets(ages: torch.Tensor, min_age: int, max_age: int) -> torch.Tensor:
    """Convert ages to CORAL binary targets."""
    K = max_age - min_age
    if K == 0:
        return torch.zeros((ages.shape[0], 1), dtype=torch.float32, device=ages.device)
    
    thresholds = torch.arange(min_age + 1, max_age + 1, device=ages.device).view(1, -1)
    a = ages.view(-1, 1)
    return (a >= thresholds).float()


def coral_loss(logits: torch.Tensor, ages: torch.Tensor, min_age: int, max_age: int) -> torch.Tensor:
    """CORAL loss function."""
    y = coral_targets(ages, min_age, max_age)
    return F.binary_cross_entropy_with_logits(logits, y)


def expected_age_from_logits(logits: torch.Tensor, min_age: int, max_age: int) -> torch.Tensor:
    """
    Convert CORAL logits to predicted age.
    
    Process:
    1. Apply sigmoid to get cumulative probabilities
    2. Derive PMF from cumulative probabilities
    3. Compute expected value
    """
    K = max_age - min_age
    if K == 0:
        return torch.full((logits.shape[0],), float(min_age), device=logits.device)
    
    p = torch.sigmoid(logits)
    
    # Derive PMF
    p1 = p[:, :1]
    plast = p[:, -1:]
    inner = p[:, :-1] - p[:, 1:]
    pmf = torch.cat([1.0 - p1, inner, plast], dim=1)
    
    # Expected value
    ages_shift = torch.arange(0, K + 1, device=logits.device, dtype=logits.dtype).view(1, -1)
    exp_shift = (pmf * ages_shift).sum(dim=1)
    
    return exp_shift + float(min_age)


# ============================================================================
# Model
# ============================================================================

class TinyViTCoral(nn.Module):
    """TinyViT + CORAL head for age estimation."""
    
    def __init__(self, img_size: int, min_age: int, max_age: int, 
                 backbone_name: str, dropout: float = 0.2):
        super().__init__()
        self.min_age = min_age
        self.max_age = max_age
        
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            num_classes=0,
            global_pool='avg'
        )
        
        feat_dim = self.backbone.num_features
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        K = max_age - min_age
        self.head = nn.Linear(feat_dim, K if K > 0 else 1)
    
    def forward(self, x):
        x = self.backbone(x)
        x = self.drop(x)
        logits = self.head(x)
        return logits


# ============================================================================
# Evaluation Functions
# ============================================================================

def build_val_transform(img_size: int):
    """Build validation transform (no augmentation)."""
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.1)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def predict_image(ckpt_path: str, img_path: str, device: torch.device):
    """
    Predict age from a single image.
    
    Args:
        ckpt_path: Path to best.pt checkpoint
        img_path: Path to input image
        device: Device to run inference on
    
    Returns:
        predicted_age: Float predicted age
        age_range: Tuple of (min_age, max_age)
        backbone: Backbone architecture name
    """
    # Load checkpoint
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    
    min_age = ckpt['min_age']
    max_age = ckpt['max_age']
    img_size = ckpt['img_size']
    backbone = ckpt['backbone']
    
    print(f"Model info: {backbone}, age range {min_age}-{max_age}")
    
    # Build model
    model = TinyViTCoral(img_size, min_age, max_age, backbone_name=backbone)
    model.load_state_dict(ckpt['model'], strict=True)
    model.to(device)
    model.eval()
    
    # Load and preprocess image
    print(f"Loading image: {img_path}")
    transform = build_val_transform(img_size)
    
    with Image.open(img_path) as im:
        im = im.convert('RGB')
        x = transform(im).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        logits = model(x)
        pred_age = expected_age_from_logits(logits, min_age, max_age).item()
    
    return pred_age, (min_age, max_age), backbone


def evaluate_val_split(ckpt_path: str, 
                       data_path: str, 
                       val_frac: float, 
                       seed: int, 
                       device: torch.device):
    """
    Evaluate model on validation split.
    
    Args:
        ckpt_path: Path to best.pt checkpoint
        data_path: Path to dataset directory or ZIP
        val_frac: Validation fraction (must match training)
        seed: Random seed (must match training)
        device: Device to run inference on
    
    Returns:
        mae: Mean Absolute Error
        acc5: Accuracy within ±5 years
        num_samples: Number of validation samples
    """
    # Load checkpoint
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    
    min_age = ckpt['min_age']
    max_age = ckpt['max_age']
    img_size = ckpt['img_size']
    backbone = ckpt['backbone']
    
    print(f"Model info: {backbone}, age range {min_age}-{max_age}")
    
    # Recreate validation split (same as training)
    root = resolve_data_path(data_path)
    print(f"Scanning dataset: {root}")
    
    samples, _, _ = scan_age_folders(
        root,
        val_frac=val_frac,
        seed=seed,
        min_age=min_age,
        max_age=max_age
    )
    
    val_items = [s for s in samples if s.split == 'val']
    print(f"Found {len(val_items)} validation samples")
    
    # Build model
    model = TinyViTCoral(img_size, min_age, max_age, backbone_name=backbone)
    model.load_state_dict(ckpt['model'], strict=True)
    model.to(device)
    model.eval()
    
    # Prepare transform
    transform = build_val_transform(img_size)
    
    # Evaluate
    abs_errors = []
    within_5 = []
    
    print("Evaluating...")
    for i, sample in enumerate(val_items):
        if (i + 1) % 100 == 0:
            print(f"  Processing {i + 1}/{len(val_items)}...")
        
        try:
            with Image.open(sample.path) as im:
                im = im.convert('RGB')
                x = transform(im).unsqueeze(0).to(device)
            
            with torch.no_grad():
                logits = model(x)
                pred_age = expected_age_from_logits(logits, min_age, max_age).item()
            
            error = abs(pred_age - sample.age)
            abs_errors.append(error)
            within_5.append(1.0 if error <= 5.0 else 0.0)
            
        except Exception as e:
            print(f"  Warning: Failed to process {sample.path}: {e}")
            continue
    
    # Calculate metrics
    mae = float(np.mean(abs_errors)) if abs_errors else float('nan')
    acc5 = float(np.mean(within_5)) if within_5 else float('nan')
    
    return mae, acc5, len(abs_errors)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Evaluate TinyViT age estimation model'
    )
    
    parser.add_argument('--ckpt', required=True,
                        help='Path to best.pt checkpoint')
    parser.add_argument('--img', default=None,
                        help='Path to single image for prediction')
    parser.add_argument('--data_path', default=None,
                        help='Path to dataset for validation evaluation')
    parser.add_argument('--val_frac', type=float, default=0.1,
                        help='Validation fraction (must match training)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (must match training)')
    
    args = parser.parse_args()
    
    # Setup device
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    print()
    
    # Single image prediction
    if args.img:
        pred_age, (min_age, max_age), backbone = predict_image(
            args.ckpt, args.img, device
        )
        print()
        print("=" * 50)
        print(f"Predicted age: {pred_age:.2f} years")
        print(f"Model trained on ages: {min_age}-{max_age}")
        print("=" * 50)
    
    # Validation set evaluation
    elif args.data_path:
        mae, acc5, num_samples = evaluate_val_split(
            args.ckpt, args.data_path, args.val_frac, args.seed, device
        )
        print()
        print("=" * 50)
        print(f"Validation Results ({num_samples} images)")
        print(f"  MAE (Mean Absolute Error): {mae:.2f} years")
        print(f"  Accuracy ±5 years: {acc5:.3f} ({acc5*100:.1f}%)")
        print("=" * 50)
    
    else:
        print("Error: Please provide either --img or --data_path")
        print()
        print("Examples:")
        print("  # Single image")
        print("  python test_tinivit.py --ckpt models/best.pt --img face.jpg")
        print()
        print("  # Validation set")
        print("  python test_tinivit.py --ckpt models/best.pt --data_path ./dataset")


if __name__ == '__main__':
    main()
