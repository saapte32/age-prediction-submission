"""
TinyViT Age Estimation - Training Script
=========================================
Trains a lightweight age estimation model using TinyViT-5M backbone with CORAL ordinal regression.
Optimized for Apple Silicon (MPS backend) and mobile deployment.

Usage:
------
python tinivit_age_coral.py \
  --data_path ./dataset \
  --from_folders \
  --min_age 20 --max_age 50 \
  --img_size 224 \
  --batch_size 64 \
  --epochs 30 \
  --output_dir ./tinivit_age \
  --seed 42

Features:
---------
- Folder-per-age dataset structure (20/, 21/, ..., 50/)
- Stratified train/val split per age
- CORAL ordinal regression for age prediction
- Automatic mixed precision (AMP) on MPS
- Best model checkpointing based on validation MAE
- Cosine learning rate schedule

Model:
------
- Backbone: TinyViT-5M (pretrained on ImageNet-1K)
- Parameters: ~5M
- Head: CORAL ordinal regression (K binary classification tasks)
"""

import os
import math
import time
import argparse
import tempfile
import zipfile
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    import timm
except ImportError:
    raise SystemExit("Please install timm: pip install timm")


# ============================================================================
# Utilities
# ============================================================================

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """Get the best available device (MPS > CUDA > CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def extract_zip_if_needed(path: str) -> str:
    """Extract ZIP file if provided, otherwise return directory path."""
    if os.path.isdir(path):
        return os.path.abspath(path)
    if path.lower().endswith('.zip'):
        tmpdir = tempfile.mkdtemp(prefix="age_zip_")
        print(f"Extracting ZIP to temporary directory: {tmpdir}")
        with zipfile.ZipFile(path, 'r') as z:
            z.extractall(tmpdir)
        return tmpdir
    raise FileNotFoundError(f"{path} is neither a directory nor a zip file")


# ============================================================================
# Dataset Handling
# ============================================================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    """Data sample with path, age label, and split assignment."""
    path: str
    age: int
    split: str  # 'train' or 'val'


def scan_age_folders(root: str, 
                      val_frac: float = 0.1, 
                      seed: int = 42,
                      min_age: int = None, 
                      max_age: int = None) -> Tuple[List[Sample], int, int]:
    """
    Scan directory structure where each folder name is an age (e.g., 20/, 21/, ..., 50/).
    
    Args:
        root: Root directory containing age folders
        val_frac: Fraction of data to use for validation (stratified per age)
        seed: Random seed for reproducible splits
        min_age: Minimum age to include (optional filter)
        max_age: Maximum age to include (optional filter)
    
    Returns:
        samples: List of Sample objects with train/val split
        min_age: Minimum age in dataset
        max_age: Maximum age in dataset
    """
    records: List[Tuple[str, int]] = []
    
    # Scan all directories
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        
        # Try to parse folder name as age
        try:
            age = int(name)
        except ValueError:
            continue
        
        # Apply age filters if specified
        if min_age is not None and age < min_age:
            continue
        if max_age is not None and age > max_age:
            continue
        
        # Collect all valid images in this age folder
        for fn in os.listdir(d):
            ext = os.path.splitext(fn)[1].lower()
            if ext in IMG_EXTS:
                records.append((os.path.join(d, fn), age))
    
    if not records:
        raise ValueError("No images found. Check dataset structure and age range.")
    
    # Stratified split: ensure each age has proportional train/val representation
    rng = np.random.default_rng(seed)
    samples: List[Sample] = []
    ages = sorted({age for _, age in records})
    
    for a in ages:
        # Get all images for this age
        paths = [p for (p, age) in records if age == a]
        
        # Shuffle and split
        idx = np.arange(len(paths))
        rng.shuffle(idx)
        n_val = max(1, int(round(len(paths) * val_frac)))
        val_idx = set(idx[:n_val].tolist())
        
        # Assign train/val split
        for i, p in enumerate(paths):
            split = 'val' if i in val_idx else 'train'
            samples.append(Sample(path=p, age=a, split=split))
    
    # Determine age range
    min_a = min(ages) if min_age is None else min_age
    max_a = max(ages) if max_age is None else max_age
    
    return samples, min_a, max_a


# ============================================================================
# Data Transforms
# ============================================================================

def build_transforms(img_size: int, train: bool = True):
    """
    Build data augmentation pipeline.
    
    Training: Random crop, flip, color jitter + ImageNet normalization
    Validation: Resize, center crop + ImageNet normalization
    """
    from torchvision import transforms
    
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                img_size, 
                scale=(0.9, 1.0),
                ratio=(0.95, 1.05)
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1,
                hue=0.05
            ),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(img_size * 1.1)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            normalize,
        ])


class AgeFolderDataset(Dataset):
    """PyTorch dataset for age prediction from folder-per-age structure."""
    
    def __init__(self, samples: List[Sample], split: str, transform):
        self.items = [s for s in samples if s.split == split]
        self.transform = transform
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        s = self.items[idx]
        with Image.open(s.path) as im:
            im = im.convert('RGB')
            x = self.transform(im)
        return x, s.age


# ============================================================================
# CORAL (Ordinal Regression)
# ============================================================================

def coral_targets(ages: torch.Tensor, min_age: int, max_age: int) -> torch.Tensor:
    """
    Convert age labels to CORAL ordinal targets.
    
    For each age, create K binary labels indicating if age >= threshold.
    Example: age=23, min=20, max=50 -> [1,1,1,0,0,...,0] (K=30 values)
    
    Args:
        ages: [B] tensor of age labels
        min_age: Minimum age in range
        max_age: Maximum age in range
    
    Returns:
        [B, K] binary targets where K = max_age - min_age
    """
    K = max_age - min_age
    if K == 0:
        return torch.zeros((ages.shape[0], 1), dtype=torch.float32, device=ages.device)
    
    # Create thresholds: [min_age+1, min_age+2, ..., max_age]
    thresholds = torch.arange(min_age + 1, max_age + 1, device=ages.device).view(1, -1)
    a = ages.view(-1, 1)
    
    # Binary labels: 1 if age >= threshold, 0 otherwise
    return (a >= thresholds).float()


def coral_loss(logits: torch.Tensor, ages: torch.Tensor, min_age: int, max_age: int) -> torch.Tensor:
    """
    CORAL loss: Binary cross-entropy with logits over ordinal targets.
    
    Args:
        logits: [B, K] model predictions
        ages: [B] age labels
        min_age: Minimum age
        max_age: Maximum age
    
    Returns:
        Scalar loss
    """
    y = coral_targets(ages, min_age, max_age)
    return F.binary_cross_entropy_with_logits(logits, y)


def expected_age_from_logits(logits: torch.Tensor, min_age: int, max_age: int) -> torch.Tensor:
    """
    Convert CORAL logits to expected age prediction.
    
    Process:
    1. Apply sigmoid to get P(age >= threshold_i) for each threshold
    2. Derive probability mass function (PMF) for each age
    3. Compute expected value: sum(pmf[i] * age[i])
    
    Args:
        logits: [B, K] CORAL logits
        min_age: Minimum age
        max_age: Maximum age
    
    Returns:
        [B] predicted ages
    """
    K = max_age - min_age
    if K == 0:
        return torch.full((logits.shape[0],), float(min_age), device=logits.device)
    
    # Convert to probabilities
    p = torch.sigmoid(logits)  # [B, K]
    
    # Derive PMF from cumulative probabilities
    p1 = p[:, :1]
    plast = p[:, -1:]
    inner = p[:, :-1] - p[:, 1:]
    pmf = torch.cat([1.0 - p1, inner, plast], dim=1)  # [B, K+1]
    
    # Compute expected value
    ages_shift = torch.arange(0, K + 1, device=logits.device, dtype=logits.dtype).view(1, -1)
    exp_shift = (pmf * ages_shift).sum(dim=1)
    
    return exp_shift + float(min_age)


# ============================================================================
# Model
# ============================================================================

class TinyViTCoral(nn.Module):
    """
    Age estimation model using TinyViT backbone with CORAL head.
    
    Architecture:
        - Backbone: TinyViT-5M (pretrained on ImageNet-1K)
        - Dropout: Regularization layer
        - Head: Linear layer for K ordinal classification tasks
    """
    
    def __init__(self, 
                 img_size: int, 
                 min_age: int, 
                 max_age: int, 
                 backbone_name: str = 'tiny_vit_5m_224.in1k', 
                 dropout: float = 0.2):
        super().__init__()
        self.min_age = min_age
        self.max_age = max_age
        
        # Load pretrained TinyViT backbone
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            num_classes=0,  # Remove classification head
            global_pool='avg'
        )
        
        # Get feature dimension
        feat_dim = self.backbone.num_features
        
        # Dropout for regularization
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # CORAL head: K binary classification tasks
        K = max_age - min_age
        self.head = nn.Linear(feat_dim, K if K > 0 else 1)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: [B, 3, H, W] input images
        
        Returns:
            [B, K] CORAL logits
        """
        x = self.backbone(x)
        x = self.drop(x)
        logits = self.head(x)
        return logits


# ============================================================================
# Training & Evaluation
# ============================================================================

def train_one_epoch(model, loader, optimizer, scaler, device, min_age, max_age):
    """Train for one epoch."""
    model.train()
    loss_sum, cnt = 0.0, 0
    mae_sum, acc5_sum = 0.0, 0.0
    
    for x, y in loader:
        x = x.to(device)
        y = y.to(device).long()
        
        optimizer.zero_grad()
        
        # Use AMP on MPS for faster training
        use_amp = (device.type == 'mps')
        if use_amp:
            with torch.autocast(device_type='mps', dtype=torch.float16):
                logits = model(x)
                loss = coral_loss(logits, y, min_age, max_age)
        else:
            logits = model(x)
            loss = coral_loss(logits, y, min_age, max_age)
        
        # Backward pass
        if scaler is not None and device.type != 'cpu':
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        # Calculate metrics
        with torch.no_grad():
            yhat = expected_age_from_logits(logits, min_age, max_age)
            mae = (yhat - y.float()).abs().mean()
            acc5 = ((yhat - y.float()).abs() <= 5.0).float().mean()
        
        bs = x.size(0)
        loss_sum += loss.item() * bs
        mae_sum += mae.item() * bs
        acc5_sum += acc5.item() * bs
        cnt += bs
    
    return loss_sum / cnt, mae_sum / cnt, acc5_sum / cnt


@torch.no_grad()
def evaluate(model, loader, device, min_age, max_age):
    """Evaluate on validation set."""
    model.eval()
    loss_sum, cnt = 0.0, 0
    mae_sum, acc5_sum = 0.0, 0.0
    
    for x, y in loader:
        x = x.to(device)
        y = y.to(device).long()
        
        logits = model(x)
        loss = coral_loss(logits, y, min_age, max_age)
        yhat = expected_age_from_logits(logits, min_age, max_age)
        mae = (yhat - y.float()).abs().mean()
        acc5 = ((yhat - y.float()).abs() <= 5.0).float().mean()
        
        bs = x.size(0)
        loss_sum += loss.item() * bs
        mae_sum += mae.item() * bs
        acc5_sum += acc5.item() * bs
        cnt += bs
    
    return loss_sum / cnt, mae_sum / cnt, acc5_sum / cnt


# ============================================================================
# Main Training Loop
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Train TinyViT age estimation model with CORAL'
    )
    
    # Data arguments
    parser.add_argument('--data_path', type=str, required=True,
                        help='Root folder or ZIP with age folders (20/, 21/, ...)')
    parser.add_argument('--from_folders', action='store_true',
                        help='Use folder-per-age dataset structure')
    parser.add_argument('--val_frac', type=float, default=0.1,
                        help='Validation split fraction')
    parser.add_argument('--min_age', type=int, default=None,
                        help='Minimum age to include')
    parser.add_argument('--max_age', type=int, default=None,
                        help='Maximum age to include')
    
    # Model arguments
    parser.add_argument('--img_size', type=int, default=224,
                        help='Input image size')
    parser.add_argument('--backbone', type=str, default='tiny_vit_5m_224.in1k',
                        help='TinyViT backbone from timm')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Dropout rate')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='./tinivit_age',
                        help='Output directory for checkpoints')
    
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Extract dataset if needed
    root = extract_zip_if_needed(args.data_path)
    
    # Scan dataset
    print(f"Scanning dataset from: {root}")
    samples, min_age, max_age = scan_age_folders(
        root,
        val_frac=args.val_frac,
        seed=args.seed,
        min_age=args.min_age,
        max_age=args.max_age
    )
    print(f"Age range: {min_age}-{max_age}")
    print(f"Total images: {len(samples)}")
    print(f"Train: {sum(1 for s in samples if s.split == 'train')}")
    print(f"Val: {sum(1 for s in samples if s.split == 'val')}")
    
    # Create datasets
    from torchvision import transforms
    t_train = build_transforms(args.img_size, train=True)
    t_val = build_transforms(args.img_size, train=False)
    
    ds_train = AgeFolderDataset(samples, 'train', t_train)
    ds_val = AgeFolderDataset(samples, 'val', t_val)
    
    # Create dataloaders
    num_workers = 0  # Set to 0 for compatibility, increase if needed
    
    dl_train = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    # Setup device and model
    device = get_device()
    print(f"Using device: {device}")
    
    model = TinyViTCoral(
        args.img_size,
        min_age,
        max_age,
        backbone_name=args.backbone,
        dropout=args.dropout
    )
    model.to(device)
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Cosine annealing schedule
    steps_per_epoch = max(1, math.ceil(len(ds_train) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs
    lr_lambda = lambda step: 0.5 * (1 + math.cos(math.pi * step / total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    
    # Gradient scaler for mixed precision (CUDA only)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    
    # Training loop
    print("\nStarting training...")
    best_mae = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        
        # Train
        tr_loss, tr_mae, tr_acc5 = train_one_epoch(
            model, dl_train, optimizer, scaler, device, min_age, max_age
        )
        
        # Evaluate
        va_loss, va_mae, va_acc5 = evaluate(
            model, dl_val, device, min_age, max_age
        )
        
        # Step scheduler
        scheduler.step()
        
        elapsed = time.time() - t0
        
        # Print progress
        print(
            f"Epoch {epoch:03d} | {elapsed:.1f}s | "
            f"train loss {tr_loss:.4f} mae {tr_mae:.2f} acc±5 {tr_acc5:.3f} | "
            f"val loss {va_loss:.4f} mae {va_mae:.2f} acc±5 {va_acc5:.3f}"
        )
        
        # Save best model
        if va_mae < best_mae:
            best_mae = va_mae
            ckpt_path = os.path.join(args.output_dir, 'best.pt')
            torch.save({
                'model': model.state_dict(),
                'min_age': min_age,
                'max_age': max_age,
                'img_size': args.img_size,
                'backbone': args.backbone,
                'epoch': epoch,
                'mae': va_mae,
                'acc5': va_acc5,
            }, ckpt_path)
            print(f"✓ Saved best checkpoint (MAE: {va_mae:.2f}) -> {ckpt_path}")
    
    print(f"\nTraining complete! Best validation MAE: {best_mae:.2f}")
    print(f"Model saved to: {os.path.join(args.output_dir, 'best.pt')}")


if __name__ == '__main__':
    main()
