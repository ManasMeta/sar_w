"""
Inference script for AISEHack Flood Competition
- TTA (8-fold)
- MC Dropout uncertainty estimation
- Threshold optimization on validation set
- Saves binary predictions as .tif files
"""

import torch
import numpy as np
import tifffile
from pathlib import Path
from torch.utils.data import DataLoader
import torch.nn.functional as F

from model import SAROpticalMambaUNet
from dataset import PredictionDataset, FloodDataset, CHANNEL_MEANS, CHANNEL_STDS, normalize, load_tif
from train import tta_predict, compute_metrics, CFG


def find_best_threshold(model, val_split, image_dir, label_dir, device,
                         thresholds=np.arange(0.3, 0.75, 0.05)):
    """Grid-search optimal threshold on validation set using TTA predictions."""
    from dataset import FloodDataset
    val_ds = FloodDataset(val_split, image_dir, label_dir, augment=False, crop_size=512)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    all_probs  = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            x = batch['image'].to(device)
            y = batch['label']
            prob = tta_predict(model, x, device)
            all_probs.append(prob.cpu())
            all_labels.append(y)

    all_probs  = torch.cat(all_probs)
    all_labels = torch.cat(all_labels)

    best_thr, best_iou = 0.5, 0.0
    print("Threshold search:")
    for thr in thresholds:
        logit = torch.logit(all_probs.clamp(1e-6, 1-1e-6))
        m = compute_metrics(logit, all_labels, threshold=thr)
        print(f"  thr={thr:.2f} → IoU={m['iou']:.4f}  F1={m['f1']:.4f}")
        if m['iou'] > best_iou:
            best_iou = m['iou']
            best_thr = thr
    print(f"\n✅ Best threshold: {best_thr:.2f} (IoU={best_iou:.4f})")
    return best_thr


def mc_dropout_uncertainty(model, x, device, n_passes=10):
    """
    Monte-Carlo Dropout for uncertainty estimation.
    Enables dropout during inference → computes variance across passes.
    High variance → uncertain → consider post-processing.
    """
    def enable_dropout(m):
        if isinstance(m, torch.nn.Dropout):
            m.train()

    model.eval()
    model.apply(enable_dropout)
    probs = []
    with torch.no_grad():
        for _ in range(n_passes):
            out  = model(x.to(device), return_aux=False)
            prob = torch.sigmoid(out)
            probs.append(prob.cpu())
    probs = torch.stack(probs)
    mean_prob = probs.mean(0)
    uncertainty = probs.std(0)   # pixel-wise uncertainty
    model.eval()
    return mean_prob, uncertainty


def predict_single(model, tif_path, device, threshold=0.5, use_tta=True, use_mcd=False):
    """Predict on a single .tif file → binary mask [H, W]"""
    img  = load_tif(tif_path)
    img  = normalize(img)
    x    = torch.from_numpy(img).unsqueeze(0)  # [1, 6, H, W]

    if use_tta:
        prob = tta_predict(model, x, device)
    elif use_mcd:
        prob, uncertainty = mc_dropout_uncertainty(model, x, device)
    else:
        model.eval()
        with torch.no_grad():
            logit = model(x.to(device), return_aux=False)
            prob  = torch.sigmoid(logit).cpu()

    mask = (prob.squeeze().numpy() > threshold).astype(np.uint8)
    return mask


def run_inference(checkpoint_path, pred_image_dir, output_dir,
                  val_split=None, image_dir=None, label_dir=None,
                  threshold=None, use_tta=True):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(output_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    # Load model
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model = SAROpticalMambaUNet(dims=ckpt['cfg'].get('dims', [64, 128, 256, 512]))
    # Use EMA weights if available, else regular
    state = ckpt.get('ema', ckpt.get('model'))
    model.load_state_dict(state)
    model = model.to(device)
    print(f"Loaded checkpoint (IoU={ckpt.get('iou', 'N/A')})")

    # Optionally find best threshold on val set
    if threshold is None and val_split and image_dir and label_dir:
        threshold = find_best_threshold(model, val_split, image_dir, label_dir, device)
    elif threshold is None:
        threshold = 0.5
        print(f"Using default threshold: {threshold}")

    # Predict on test images
    pred_dir = Path(pred_image_dir)
    tif_files = sorted(pred_dir.glob('*.tif'))
    print(f"\nRunning inference on {len(tif_files)} files...")

    for tif_path in tif_files:
        mask = predict_single(model, tif_path, device, threshold=threshold,
                              use_tta=use_tta)
        out_path = out_dir / tif_path.name
        tifffile.imwrite(str(out_path), mask)
        n_flood = mask.sum()
        print(f"  {tif_path.name}: {n_flood} flood pixels ({n_flood/mask.size*100:.1f}%)")

    print(f"\n✅ Predictions saved to: {out_dir}")


if __name__ == '__main__':
    run_inference(
        checkpoint_path = 'outputs/best_model.pth',
        pred_image_dir  = CFG['pred_dir'],
        output_dir      = 'outputs/predictions',
        val_split       = CFG['val_split'],
        image_dir       = CFG['image_dir'],
        label_dir       = CFG['label_dir'],
        threshold       = None,   # auto-search
        use_tta         = True,
    )
