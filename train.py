"""
Training script for SAROptical-MambaUNet
Features:
  - Mixed precision (AMP)
  - Cosine annealing with warm restarts
  - EMA model averaging
  - Test-time augmentation (TTA) for validation
  - Gradient clipping + accumulation
  - Auto checkpoint saving
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import numpy as np
from pathlib import Path
from copy import deepcopy
import json
import time

from model import SAROpticalMambaUNet, FloodSegmentationLoss
from dataset import build_dataloaders


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

CFG = {
    # Paths — update these to match your folder structure
    'train_split': 'split/train.txt',
    'val_split':   'split/val.txt',
    'image_dir':   'image',
    'label_dir':   'label',
    'pred_dir':    'prediction/image',
    'out_dir':     'outputs',

    # Model
    'dims': [64, 128, 256, 512],

    # Training
    'epochs':      80,
    'batch_size':  4,
    'accum_steps': 2,          # effective batch = 8
    'crop_size':   448,
    'lr':          2e-4,
    'weight_decay': 1e-4,
    'grad_clip':   2.0,
    'num_workers': 4,

    # EMA
    'ema_decay': 0.9997,

    # Scheduler: CosineAnnealingWarmRestarts
    'T_0': 20,   # restart every 20 epochs
    'T_mult': 1,
}


# ─────────────────────────────────────────────────────────────────────────────
# EMA (Exponential Moving Average)
# ─────────────────────────────────────────────────────────────────────────────

class ModelEMA:
    def __init__(self, model, decay=0.9997):
        self.ema = deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema_p, m_p in zip(self.ema.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(m_p.data, alpha=1 - self.decay)
        for ema_b, m_b in zip(self.ema.buffers(), model.buffers()):
            ema_b.copy_(m_b)


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(preds, targets, threshold=0.5):
    """Compute IoU, F1, Precision, Recall for flood class"""
    p = (torch.sigmoid(preds) > threshold).float()
    t = targets.float()
    tp = (p * t).sum().item()
    fp = (p * (1 - t)).sum().item()
    fn = ((1 - p) * t).sum().item()
    tn = ((1 - p) * (1 - t)).sum().item()
    iou       = tp / (tp + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    return {'iou': iou, 'f1': f1, 'precision': precision, 'recall': recall}


# ─────────────────────────────────────────────────────────────────────────────
# TEST-TIME AUGMENTATION (TTA)
# ─────────────────────────────────────────────────────────────────────────────

def tta_predict(model, x, device):
    """
    8-fold TTA: original + 3 rotations + their flips
    Averages sigmoid probabilities across all augmentations.
    """
    model.eval()
    preds = []
    augments = [
        lambda t: t,
        lambda t: t.flip(-1),
        lambda t: t.flip(-2),
        lambda t: t.flip(-1).flip(-2),
        lambda t: t.transpose(-1, -2),
        lambda t: t.transpose(-1, -2).flip(-1),
        lambda t: t.transpose(-1, -2).flip(-2),
        lambda t: t.transpose(-1, -2).flip(-1).flip(-2),
    ]
    deaugs = [
        lambda t: t,
        lambda t: t.flip(-1),
        lambda t: t.flip(-2),
        lambda t: t.flip(-1).flip(-2),
        lambda t: t.transpose(-1, -2),
        lambda t: t.flip(-1).transpose(-1, -2),
        lambda t: t.flip(-2).transpose(-1, -2),
        lambda t: t.flip(-1).flip(-2).transpose(-1, -2),
    ]
    with torch.no_grad():
        for aug, deaug in zip(augments, deaugs):
            inp  = aug(x)
            out  = model(inp, return_aux=False)
            prob = torch.sigmoid(out)
            preds.append(deaug(prob))
    return torch.stack(preds).mean(0)


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN / VALIDATE
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, scaler, device, accum_steps):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    for step, batch in enumerate(loader):
        x = batch['image'].to(device, non_blocking=True)
        y = batch['label'].to(device, non_blocking=True)

        with autocast():
            logits, aux = model(x, return_aux=True)
            losses = criterion(logits, y, aux)
            loss = losses['total'] / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip'])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += losses['total'].item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device, use_tta=False):
    model.eval()
    total_loss = 0.0
    all_metrics = []
    for batch in loader:
        x = batch['image'].to(device)
        y = batch['label'].to(device)
        if use_tta:
            prob  = tta_predict(model, x, device)
            logit = torch.logit(prob.clamp(1e-6, 1-1e-6))
        else:
            logit = model(x, return_aux=False)
        losses = criterion(logit, y, aux_preds=None)
        total_loss += losses['total'].item()
        m = compute_metrics(logit, y)
        all_metrics.append(m)
    avg_metrics = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0]}
    avg_metrics['loss'] = total_loss / len(loader)
    return avg_metrics


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    out_dir = Path(CFG['out_dir'])
    out_dir.mkdir(exist_ok=True)

    # Data
    train_loader, val_loader = build_dataloaders(CFG)
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")

    # Model
    model = SAROpticalMambaUNet(dims=CFG['dims']).to(device)
    ema   = ModelEMA(model, decay=CFG['ema_decay'])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params/1e6:.2f}M")

    # Loss, Optimizer, Scheduler
    criterion = FloodSegmentationLoss(alpha=0.7, beta=0.3, gamma=2.0,
                                       w_bce=0.25, w_dice=0.35,
                                       w_tversky=0.3, w_boundary=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=CFG['lr'],
                             weight_decay=CFG['weight_decay'])
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=CFG['T_0'],
                                             T_mult=CFG['T_mult'], eta_min=1e-6)
    scaler = GradScaler()

    best_iou = 0.0
    history  = []

    for epoch in range(1, CFG['epochs'] + 1):
        t0 = time.time()
        # --- Train ---
        train_loss = train_epoch(model, train_loader, optimizer, criterion,
                                  scaler, device, CFG['accum_steps'])
        ema.update(model)
        scheduler.step()

        # --- Validate (with EMA model + TTA every 5 epochs) ---
        use_tta = (epoch % 5 == 0)
        val_metrics = validate(ema.ema, val_loader, criterion, device, use_tta)

        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]
        print(
            f"Epoch {epoch:03d}/{CFG['epochs']} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val IoU: {val_metrics['iou']:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f} | "
            f"LR: {lr_now:.2e} | "
            f"TTA: {use_tta} | "
            f"{elapsed:.0f}s"
        )
        history.append({'epoch': epoch, 'train_loss': train_loss, **val_metrics})

        # Save best
        if val_metrics['iou'] > best_iou:
            best_iou = val_metrics['iou']
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'ema':   ema.ema.state_dict(),
                'iou':   best_iou,
                'cfg':   CFG,
            }, out_dir / 'best_model.pth')
            print(f"  ✅ New best IoU: {best_iou:.4f} — saved!")

        # Save latest
        if epoch % 10 == 0:
            torch.save({'epoch': epoch, 'model': model.state_dict()},
                       out_dir / f'ckpt_epoch{epoch:03d}.pth')

    # Save history
    with open(out_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\n🏆 Training complete. Best Val IoU: {best_iou:.4f}")


if __name__ == '__main__':
    main()
