"""
Dataset loader for AISEHack Flood Segmentation
Handles: .tif multi-channel input, label files, normalization, augmentation
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import tifffile
from pathlib import Path
import random


# ─────────────────────────────────────────────────────────────────────────────
# CHANNEL STATS (computed from training set — update after first pass)
# Channels: HH, HV, Green, Red, NIR, SWIR
# ─────────────────────────────────────────────────────────────────────────────

CHANNEL_MEANS = np.array([-12.5, -18.2, 0.08, 0.10, 0.25, 0.12], dtype=np.float32)
CHANNEL_STDS  = np.array([4.2,    3.8,  0.05, 0.06, 0.09, 0.07], dtype=np.float32)


def load_tif(path):
    """Load a .tif file → numpy array [C, H, W] or [H, W]"""
    arr = tifffile.imread(str(path))
    if arr.ndim == 2:
        return arr[np.newaxis]
    if arr.ndim == 3 and arr.shape[-1] < arr.shape[0]:  # HWC → CHW
        arr = arr.transpose(2, 0, 1)
    return arr.astype(np.float32)


def normalize(img, means=CHANNEL_MEANS, stds=CHANNEL_STDS):
    """Per-channel z-score normalization with SAR dB handling"""
    out = img.copy()
    # SAR channels (0,1) — convert to linear scale then normalize
    # If already in dB (typically -30 to 0 range)
    for c in range(min(2, out.shape[0])):
        out[c] = np.clip(out[c], -40, 5)  # dB clamp
    for c in range(out.shape[0]):
        out[c] = (out[c] - means[c]) / (stds[c] + 1e-8)
    return out


class RandomFlip:
    def __call__(self, img, lbl):
        if random.random() > 0.5:
            img = img[:, :, ::-1].copy()
            lbl = lbl[:, :, ::-1].copy()
        if random.random() > 0.5:
            img = img[:, ::-1, :].copy()
            lbl = lbl[:, ::-1, :].copy()
        return img, lbl


class RandomRotate90:
    def __call__(self, img, lbl):
        k = random.randint(0, 3)
        img = np.rot90(img, k, axes=(1, 2)).copy()
        lbl = np.rot90(lbl, k, axes=(1, 2)).copy()
        return img, lbl


class RandomCrop:
    def __init__(self, size=384):
        self.size = size
    def __call__(self, img, lbl):
        H, W = img.shape[1], img.shape[2]
        if H <= self.size and W <= self.size:
            return img, lbl
        y = random.randint(0, H - self.size)
        x = random.randint(0, W - self.size)
        return img[:, y:y+self.size, x:x+self.size], \
               lbl[:, y:y+self.size, x:x+self.size]


class MixupPatch:
    """
    Flood-aware mixup: blend two patches, but only mix non-flood regions
    to prevent creating ambiguous flood boundaries.
    """
    def __init__(self, alpha=0.2, p=0.3):
        self.alpha = alpha
        self.p = p
    def __call__(self, img1, lbl1, img2, lbl2):
        if random.random() > self.p:
            return img1, lbl1
        lam = np.random.beta(self.alpha, self.alpha)
        # Only mix pixels where both are non-flood
        non_flood = (lbl1 == 0) & (lbl2 == 0)
        mixed_img = img1.copy()
        mixed_img[:, non_flood[0]] = (lam * img1[:, non_flood[0]] +
                                       (1 - lam) * img2[:, non_flood[0]])
        return mixed_img, lbl1


class FloodDataset(Dataset):
    def __init__(self, split_file, image_dir, label_dir,
                 augment=True, crop_size=448):
        self.image_dir  = Path(image_dir)
        self.label_dir  = Path(label_dir)
        self.augment    = augment
        self.crop_size  = crop_size

        # Read split file
        with open(split_file) as f:
            self.ids = [line.strip() for line in f if line.strip()]

        self.flip    = RandomFlip()
        self.rot90   = RandomRotate90()
        self.crop    = RandomCrop(crop_size)
        self.mixup   = MixupPatch(p=0.25)

    def __len__(self):
        return len(self.ids)

    def _load_pair(self, idx):
        fid = self.ids[idx]
        img = load_tif(self.image_dir / f"{fid}.tif")  # [6, H, W]
        lbl = load_tif(self.label_dir / f"{fid}.tif")  # [1, H, W] with 0/1
        # Ensure binary label
        lbl = (lbl > 0).astype(np.float32)
        return img, lbl

    def __getitem__(self, idx):
        img, lbl = self._load_pair(idx)
        img = normalize(img)

        if self.augment:
            img, lbl = self.crop(img, lbl)
            img, lbl = self.flip(img, lbl)
            img, lbl = self.rot90(img, lbl)
            # Mixup
            if random.random() < 0.25:
                idx2 = random.randint(0, len(self) - 1)
                img2, lbl2 = self._load_pair(idx2)
                img2 = normalize(img2)
                img2, lbl2 = self.crop(img2, lbl2)
                img, lbl = self.mixup(img, lbl, img2, lbl2)

        return {
            'image': torch.from_numpy(img),
            'label': torch.from_numpy(lbl),
            'id':    self.ids[idx],
        }


class PredictionDataset(Dataset):
    """For inference on unlabeled test patches"""
    def __init__(self, image_dir):
        self.image_dir = Path(image_dir)
        self.ids = sorted([f.stem for f in self.image_dir.glob('*.tif')])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        fid = self.ids[idx]
        img = load_tif(self.image_dir / f"{fid}.tif")
        img = normalize(img)
        return {
            'image': torch.from_numpy(img),
            'id':    fid,
        }


def compute_channel_stats(image_dir, split_file, n_samples=None):
    """Compute per-channel mean/std from training set for normalization."""
    from pathlib import Path
    ids = Path(split_file).read_text().strip().split('\n')
    if n_samples:
        ids = ids[:n_samples]
    sums   = np.zeros(6)
    sum_sq = np.zeros(6)
    count  = 0
    for fid in ids:
        img = load_tif(Path(image_dir) / f"{fid.strip()}.tif")
        for c in range(min(6, img.shape[0])):
            sums[c]   += img[c].mean()
            sum_sq[c] += (img[c]**2).mean()
        count += 1
    means = sums / count
    stds  = np.sqrt(sum_sq / count - means**2)
    print("CHANNEL_MEANS =", means.tolist())
    print("CHANNEL_STDS  =", stds.tolist())
    return means, stds


def build_dataloaders(cfg):
    train_ds = FloodDataset(
        cfg['train_split'], cfg['image_dir'], cfg['label_dir'],
        augment=True, crop_size=cfg.get('crop_size', 448)
    )
    val_ds = FloodDataset(
        cfg['val_split'], cfg['image_dir'], cfg['label_dir'],
        augment=False, crop_size=512
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg['batch_size'], shuffle=True,
        num_workers=cfg.get('num_workers', 4), pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=2, pin_memory=True,
    )
    return train_loader, val_loader
