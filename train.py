#!/usr/bin/env python3
"""
train.py  —  MHCV-Net full training loop for SLURM GPU cluster.

Typical invocations
-------------------
Local sanity check (CPU, 1 epoch):
    python train.py --epochs 1 --batch-size 8 --workers 0

Cluster (via submit.sh):
    sbatch submit.sh

Resume an interrupted run:
    python train.py --resume runs/<run_dir>/checkpoints/last.pt
"""

import os
import sys
import json
import time
import logging
import argparse
import warnings
import csv as csv_module
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, precision_recall_curve

from mhcv_net import preprocess_clinical, SVSPatchDataset, MHCVNet

# Suppress pandas fragmentation warning (wide CSVs) regardless of warning category
warnings.filterwarnings("ignore", message=".*fragmented.*")


# ── Argument parser ──────────────────────────────────────────────────────────

def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MHCV-Net training")

    g = p.add_argument_group("Paths")
    g.add_argument("--data-dir",   default=None,
                   help="Path to the 'Prat 4' data directory. "
                        "Auto-detected (script/../Prat 4) if omitted.")
    g.add_argument("--output-dir", default="runs",
                   help="Root directory for run artefacts.")

    g = p.add_argument_group("Training")
    g.add_argument("--epochs",       type=int,   default=20)
    g.add_argument("--batch-size",   type=int,   default=32)
    g.add_argument("--lr",           type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--workers",      type=int,   default=8,
                   help="DataLoader num_workers (0 = single-process, for local debug).")
    g.add_argument("--seed",         type=int,   default=42)

    g = p.add_argument_group("Model")
    g.add_argument("--vit-blocks", type=int,   default=2,
                   help="Number of ViT encoder blocks to fine-tune (from the end).")
    g.add_argument("--grad-clip",  type=float, default=1.0,
                   help="Max gradient norm for clipping (0 = disabled).")
    g.add_argument("--lr-pretrained", type=float, default=None,
                   help="LR for pretrained branches (CNN, ViT). "
                        "Defaults to --lr / 10 if not set. "
                        "Clinical MLP and Fusion Head always use --lr.")
    g.add_argument("--mode", default="full",
                   choices=["full", "clinical", "visual", "cnn_clinical", "vit_clinical"],
                   help=(
                       "Ablation mode — which branches are active:\n"
                       "  full          : CNN + ViT + Clinical  (default)\n"
                       "  clinical      : Clinical MLP only\n"
                       "  visual        : CNN + ViT only\n"
                       "  cnn_clinical  : CNN + Clinical\n"
                       "  vit_clinical  : ViT + Clinical\n"
                       "Inactive branches are replaced with zero vectors."
                   ))

    g = p.add_argument_group("Two-stage training")
    g.add_argument("--warmup-epochs", type=int, default=3,
                   help="Number of epochs to train with CNN+ViT frozen (stage 1). "
                        "Set to 0 to disable two-stage training.")

    g = p.add_argument_group("LR schedule / early stopping")
    g.add_argument("--patience",   type=int, default=5,
                   help="ReduceLROnPlateau: halve LR after this many epochs "
                        "without val-AUC improvement.")
    g.add_argument("--early-stop", type=int, default=10,
                   help="Stop training if val AUC does not improve for this many "
                        "consecutive epochs (0 = disabled).")

    g = p.add_argument_group("Resume")
    g.add_argument("--resume", default=None,
                   help="Path to a checkpoint (last.pt or best.pt) to resume from.")

    g = p.add_argument_group("Debug")
    g.add_argument("--fast-dev-run", type=int, default=0, metavar="N",
                   help="Limit each epoch to N batches (0 = full epoch). "
                        "Use for local sanity checks before cluster submission.")

    return p.parse_args()


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging(run_dir: Path) -> logging.Logger:
    log = logging.getLogger("mhcvnet")
    log.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console — UTF-8 safe (important on Windows where stdout may be cp1252)
    import io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        stream = sys.stdout
    elif hasattr(sys.stdout, "buffer"):
        stream = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="backslashreplace")
    else:
        stream = sys.stdout
    ch = logging.StreamHandler(stream)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    log.addHandler(ch)

    # File — everything (DEBUG included: shapes, class weights, etc.)
    fh = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.addHandler(fh)

    return log


# ── Metrics CSV ──────────────────────────────────────────────────────────────

class MetricsCSV:
    """Appends one row per (epoch, split) pair to metrics.csv."""

    FIELDS = [
        "epoch", "split",
        "loss", "acc", "balanced_acc", "auc", "f1_ilc", "f1_ilc_opt", "threshold",
        "lr", "epoch_time_s",
    ]

    def __init__(self, path: Path):
        self.path = path
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv_module.DictWriter(f, fieldnames=self.FIELDS).writeheader()

    def write(self, **kwargs):
        row = dict.fromkeys(self.FIELDS, "")
        row.update(kwargs)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv_module.DictWriter(f, fieldnames=self.FIELDS).writerow(row)


# ── One epoch ────────────────────────────────────────────────────────────────

def run_epoch(
    model:      MHCVNet,
    loader:     DataLoader,
    optimizer:  torch.optim.Optimizer,
    scaler,
    device:     torch.device,
    use_amp:    bool,
    grad_clip:  float,
    train:      bool,
    max_batches: int = 0,
    mode:       str  = "full",
) -> dict:
    """
    Run one full pass over ``loader``.

    Returns a dict with keys: loss, acc, balanced_acc, auc, f1_ilc.
    """
    model.train(train)

    total_loss                         = 0.0
    all_labels: list[int]              = []
    all_preds:  list[int]              = []
    all_probs:  list[float]            = []   # ILC probability for AUC

    for batch_idx, (img, clin, labels) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        img    = img.to(device, non_blocking=True)
        clin   = clin.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(img, clin, mode=mode)
                loss   = model.criterion(logits, labels)

        if train:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=grad_clip,
                )
            scaler.step(optimizer)
            scaler.update()

        total_loss += loss.item() * labels.size(0)

        # Detach and move to CPU for metric accumulation
        probs = torch.softmax(logits.detach().float(), dim=1)[:, 1]
        preds = logits.detach().argmax(dim=1)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)
    n      = len(y_true)

    auc = (
        float(roc_auc_score(y_true, y_prob))
        if len(np.unique(y_true)) == 2
        else float("nan")
    )

    # Optimal threshold: find threshold that maximises F1 on this split
    if len(np.unique(y_true)) == 2:
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        best_idx  = int(np.argmax(f1_scores))
        best_thr  = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
        y_pred_opt = (y_prob >= best_thr).astype(int)
    else:
        best_thr   = 0.5
        y_pred_opt = y_pred

    return {
        "loss":         total_loss / n,
        "acc":          float((y_true == y_pred).mean()),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_ilc":       float(f1_score(y_true, y_pred,     pos_label=1, zero_division=0)),
        "f1_ilc_opt":   float(f1_score(y_true, y_pred_opt, pos_label=1, zero_division=0)),
        "threshold":    best_thr,
        "auc":          auc,
    }


# ── Checkpoint helper ────────────────────────────────────────────────────────

def _make_ckpt(epoch, model, optimizer, scheduler, best_auc, no_improve, args):
    return {
        "epoch":      epoch,
        "model":      model.state_dict(),
        "optimizer":  optimizer.state_dict(),
        "scheduler":  scheduler.state_dict(),
        "best_auc":   best_auc,
        "no_improve": no_improve,
        "args":       vars(args),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = get_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True   # faster for fixed input size

    # ── Run directory ──────────────────────────────────────────────────────
    job_id    = os.environ.get("SLURM_JOB_ID", "local")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = Path(args.output_dir) / f"{timestamp}_job{job_id}"
    ckpt_dir  = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    log     = setup_logging(run_dir)
    metrics = MetricsCSV(run_dir / "metrics.csv")

    # Save hyperparameters for reproducibility
    (run_dir / "args.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )

    # ── Device ────────────────────────────────────────────────────────────
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    # torch.amp.GradScaler is the preferred API in PyTorch ≥2.0;
    # fall back to the legacy cuda-specific constructor for older installs.
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except TypeError:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    log.info("=" * 70)
    log.info("  MHCV-Net Training")
    log.info("=" * 70)
    log.info(f"Run dir      : {run_dir.resolve()}")
    log.info(f"SLURM job    : {job_id}")
    log.info(f"Device       : {device}  |  AMP: {'on' if use_amp else 'off'}")
    log.info(f"Mode         : {args.mode}")
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        log.info(f"GPU          : {prop.name}  ({prop.total_memory / 1e9:.1f} GB VRAM)")
    log.info(f"Seed         : {args.seed}")

    # ── Paths ─────────────────────────────────────────────────────────────
    if args.data_dir is None:
        args.data_dir = str(Path(__file__).resolve().parent.parent / "Prat 4")

    data_dir    = Path(args.data_dir)
    DEMO_CSV    = data_dir / "Clinical_Demographic_Data.csv"
    TREAT_CSV   = data_dir / "Clinical_Treatment_Data.csv"
    PATCHES_DIR = data_dir / "MRI_and_SVS_Patches"
    TRAIN_CSV   = data_dir / "train_patients.csv"
    TEST_CSV    = data_dir / "test_patients.csv"

    log.info(f"Data dir     : {data_dir.resolve()}")

    for f in [DEMO_CSV, TREAT_CSV, PATCHES_DIR, TRAIN_CSV, TEST_CSV]:
        if not f.exists():
            log.error(f"Missing: {f}")
            sys.exit(1)

    # ── Clinical preprocessing ────────────────────────────────────────────
    log.info("\n[1] Clinical preprocessing ...")
    patient_vectors, d_in, feature_names = preprocess_clinical(
        str(DEMO_CSV), str(TREAT_CSV)
    )
    log.info(f"    d_in             : {d_in}")
    log.info(f"    Patients encoded : {len(patient_vectors)}")

    # ── Datasets ──────────────────────────────────────────────────────────
    log.info("\n[2] Building datasets ...")
    train_ds = SVSPatchDataset(str(PATCHES_DIR), str(TRAIN_CSV), patient_vectors, augment=True)
    val_ds   = SVSPatchDataset(str(PATCHES_DIR), str(TEST_CSV),  patient_vectors, augment=False)
    log.info(f"    Train : {len(train_ds):,} items")
    log.info(f"    Val   : {len(val_ds):,}   items")

    # Class weights from training patch counts (IDC=0, ILC=1)
    train_labels = [s[3] for s in train_ds.samples]
    n_total = len(train_labels)
    n_idc   = train_labels.count(0)
    n_ilc   = train_labels.count(1)
    w_idc   = n_total / (2.0 * max(n_idc, 1))
    w_ilc   = n_total / (2.0 * max(n_ilc, 1))
    class_weights = torch.tensor([w_idc, w_ilc], dtype=torch.float32, device=device)
    log.info(f"    Train patches    : IDC={n_idc:,}  ILC={n_ilc:,}")
    log.info(f"    Class weights    : IDC={w_idc:.3f}  ILC={w_ilc:.3f}")

    # ── DataLoaders ───────────────────────────────────────────────────────
    loader_kw: dict = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )
    if args.workers > 0:
        loader_kw["prefetch_factor"] = 2

    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kw)
    log.info(f"\n    Batches/epoch  : train={len(train_loader):,}  val={len(val_loader):,}")

    # ── Model ─────────────────────────────────────────────────────────────
    log.info("\n[3] Building model ...")
    model = MHCVNet(
        clinical_input_dim=d_in,
        vit_trainable_blocks=args.vit_blocks,
        class_weights=class_weights,
    ).to(device)

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"    Total params     : {total_p:,}")
    log.info(f"    Trainable params : {train_p:,}")
    log.debug(f"    ViT fine-tune    : last {args.vit_blocks} encoder blocks + ln")

    # Differential LR: pretrained branches (CNN, ViT) get lower LR
    # to avoid catastrophic forgetting; new branches get full LR.
    lr_pretrained = args.lr_pretrained if args.lr_pretrained is not None else args.lr / 10.0
    lr_new        = args.lr

    def _params(module):
        return [p for p in module.parameters() if p.requires_grad]

    param_groups = [
        {"params": _params(model.cnn_branch),      "lr": lr_pretrained, "name": "cnn"},
        {"params": _params(model.vit_branch),      "lr": lr_pretrained, "name": "vit"},
        {"params": _params(model.clinical_branch), "lr": lr_new,        "name": "clinical"},
        {"params": _params(model.fusion_head),     "lr": lr_new,        "name": "fusion"},
    ]
    # Filter out empty groups (e.g. when a branch is fully frozen)
    param_groups = [g for g in param_groups if len(g["params"]) > 0]

    log.info(f"    LR pretrained    : {lr_pretrained:.2e}  (CNN, ViT)")
    log.info(f"    LR new heads     : {lr_new:.2e}  (Clinical MLP, Fusion)")

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=args.patience,
    )

    # ── Resume ────────────────────────────────────────────────────────────
    start_epoch, best_auc, no_improve = 0, 0.0, 0
    if args.resume:
        log.info(f"\nResuming from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_auc    = ckpt["best_auc"]
        no_improve  = ckpt.get("no_improve", 0)
        log.info(f"    Resumed from epoch {ckpt['epoch']}  best_auc={best_auc:.4f}")

    # ── Training loop ─────────────────────────────────────────────────────
    fdr_note = f"  [FAST-DEV-RUN: {args.fast_dev_run} batches/epoch]" \
               if args.fast_dev_run > 0 else ""
    log.info(
        f"\n[4] Training  epochs={args.epochs}  "
        f"batch={args.batch_size}  lr={args.lr}  "
        f"workers={args.workers}{fdr_note}\n"
    )
    HDR = (
        f"{'Ep':>4}  {'Split':>5}  {'Loss':>8}  {'Acc':>6}  "
        f"{'BalAcc':>7}  {'AUC':>7}  {'F1-ILC':>7}  {'F1-OPT':>7}  {'Thr':>5}  {'LR':>9}  {'Time':>7}"
    )
    SEP = "-" * len(HDR)
    log.info(HDR)
    log.info(SEP)

    def _set_visual_frozen(frozen: bool):
        """Freeze or unfreeze CNN and ViT branches."""
        for module in [model.cnn_branch, model.vit_branch]:
            for p in module.parameters():
                if p.requires_grad is not frozen:
                    p.requires_grad = not frozen

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        # ── Two-stage training ────────────────────────────────────────────
        if args.warmup_epochs > 0:
            if epoch < args.warmup_epochs:
                if epoch == 0:
                    _set_visual_frozen(True)
                    log.info(f"\n[Stage 1] CNN+ViT frozen — training Clinical+Fusion only "
                             f"for {args.warmup_epochs} epochs")
            elif epoch == args.warmup_epochs:
                _set_visual_frozen(False)
                log.info(f"\n[Stage 2] CNN+ViT unfrozen — fine-tuning all branches")

        tr = run_epoch(model, train_loader, optimizer, scaler,
                       device, use_amp, args.grad_clip, train=True,
                       max_batches=args.fast_dev_run, mode=args.mode)
        va = run_epoch(model, val_loader,   optimizer, scaler,
                       device, use_amp, args.grad_clip, train=False,
                       max_batches=args.fast_dev_run, mode=args.mode)

        epoch_secs = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        for split, m in [("train", tr), ("val", va)]:
            auc_str = f"{m['auc']:>7.4f}" if not np.isnan(m["auc"]) else "    nan"
            log.info(
                f"{epoch + 1:>4}  {split:>5}  {m['loss']:>8.4f}  {m['acc']:>6.3f}  "
                f"{m['balanced_acc']:>7.3f}  {auc_str}  {m['f1_ilc']:>7.4f}  "
                f"{m['f1_ilc_opt']:>7.4f}  {m['threshold']:>5.3f}  "
                f"{current_lr:>9.2e}  {epoch_secs:>6.1f}s"
            )
            metrics.write(
                epoch=epoch + 1,
                split=split,
                loss=f"{m['loss']:.6f}",
                acc=f"{m['acc']:.6f}",
                balanced_acc=f"{m['balanced_acc']:.6f}",
                auc=f"{m['auc']:.6f}" if not np.isnan(m["auc"]) else "",
                f1_ilc=f"{m['f1_ilc']:.6f}",
                f1_ilc_opt=f"{m['f1_ilc_opt']:.6f}",
                threshold=f"{m['threshold']:.4f}",
                lr=f"{current_lr:.2e}",
                epoch_time_s=f"{epoch_secs:.1f}",
            )

        scheduler.step(va["auc"] if not np.isnan(va["auc"]) else 0.0)

        # Checkpoint: best (by val AUC) and last (for resume)
        is_best = not np.isnan(va["auc"]) and va["auc"] > best_auc
        if is_best:
            best_auc   = va["auc"]
            no_improve = 0
            torch.save(
                _make_ckpt(epoch, model, optimizer, scheduler, best_auc, 0, args),
                ckpt_dir / "best.pt",
            )
            log.info(f"  *** New best AUC={best_auc:.4f}  →  best.pt saved ***")
        else:
            no_improve += 1

        torch.save(
            _make_ckpt(epoch, model, optimizer, scheduler, best_auc, no_improve, args),
            ckpt_dir / "last.pt",
        )

        log.info(SEP)

        if args.early_stop > 0 and no_improve >= args.early_stop:
            log.info(
                f"\nEarly stopping: val AUC did not improve for "
                f"{no_improve} consecutive epochs."
            )
            break

    # ── Final summary ─────────────────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info("  Training complete")
    log.info(f"  Best val AUC : {best_auc:.4f}")
    log.info(f"  Best ckpt    : {(ckpt_dir / 'best.pt').resolve()}")
    log.info(f"  Last ckpt    : {(ckpt_dir / 'last.pt').resolve()}")
    log.info(f"  Metrics CSV  : {(run_dir / 'metrics.csv').resolve()}")
    log.info(f"  Train log    : {(run_dir / 'train.log').resolve()}")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
