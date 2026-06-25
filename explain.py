#!/usr/bin/env python3
"""
explain.py  —  XAI explanations for MHCV-Net (CPU-compatible).

Generates:
  1. Grad-CAM heatmaps  — from the Visual-Only (or Full) model checkpoint
  2. SHAP bar charts    — from the Clinical-Only (or Full) model checkpoint

Usage (on cluster or local):
    python explain.py \
        --visual-ckpt  runs/<visual_run>/checkpoints/best.pt \
        --clinical-ckpt runs/<clinical_run>/checkpoints/best.pt \
        --data-dir     ~/data/Part_4 \
        --out-dir      xai_outputs \
        --n-samples    4

Outputs (in --out-dir):
    gradcam_IDC_<i>.png   — Grad-CAM overlay for IDC patches
    gradcam_ILC_<i>.png   — Grad-CAM overlay for ILC patches
    shap_top20.png        — SHAP bar chart (top 20 clinical features)
    shap_values.csv       — Full SHAP values for all features
"""

import os
import sys
import argparse
import csv as csv_module
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ── Local import ──────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from mhcv_net import (
    preprocess_clinical, SVSPatchDataset, MHCVNet,
    compute_gradcam, explain_clinical_shap, QUADRANT_TRANSFORM,
    split_patch_to_quadrants,
)


# ── Args ──────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser(description="MHCV-Net XAI explanations")
    p.add_argument("--visual-ckpt",   required=True,
                   help="Path to visual (or full) model best.pt")
    p.add_argument("--clinical-ckpt", required=True,
                   help="Path to clinical (or full) model best.pt")
    p.add_argument("--data-dir",      default=None,
                   help="Path to Part_4 data directory")
    p.add_argument("--out-dir",       default="xai_outputs")
    p.add_argument("--n-samples",     type=int, default=4,
                   help="Number of IDC + ILC patches to visualise")
    return p.parse_args()


# ── Grad-CAM ─────────────────────────────────────────────────────────────────

def make_gradcam_overlay(img_tensor: torch.Tensor,
                         cam: np.ndarray) -> Image.Image:
    """
    Blend original image with Grad-CAM heatmap (jet colormap).
    img_tensor : [3, 224, 224] ImageNet-normalised tensor
    cam        : [224, 224] float32 in [0, 1]
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    # Denormalise image
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img  = img_tensor.numpy().transpose(1, 2, 0)
    img  = (img * std + mean).clip(0, 1)

    # Heatmap (jet colormap)
    colormap = cm.get_cmap("jet")
    heatmap  = colormap(cam)[..., :3]          # [H, W, 3]

    # Blend
    blended = 0.55 * img + 0.45 * heatmap
    blended = (blended * 255).astype(np.uint8)

    return Image.fromarray(blended)


def run_gradcam(model: MHCVNet,
                patches: list,
                labels: list,
                feature_names,
                out_dir: Path,
                device: torch.device,
                n_samples: int = 4):
    """
    Generate Grad-CAM overlays for n_samples IDC and ILC patches.
    patches: list of (img_tensor [3,224,224], clin_tensor, label)
    """
    print("\n[Grad-CAM] Generating heatmaps ...")
    model.eval()

    counts = {0: 0, 1: 0}  # IDC, ILC
    label_name = {0: "IDC", 1: "ILC"}

    for img_t, clin_t, label in patches:
        cls = int(label)
        if counts[cls] >= n_samples:
            continue

        img_b  = img_t.unsqueeze(0).to(device)   # [1,3,224,224]
        clin_b = clin_t.unsqueeze(0).to(device)  # [1, d_in]

        # Need gradients → train mode for hooks, but zero grad
        model.train()
        model.zero_grad()

        logits = model(img_b, clin_b, mode="visual")
        target_class = cls
        score = logits[0, target_class]
        score.backward()

        cam = compute_gradcam(
            model.gradcam_feature_maps,
            model.gradcam_gradients,
            target_size=(224, 224),
        )  # [1, 224, 224]

        cam_np = cam[0].detach().cpu().numpy()
        overlay = make_gradcam_overlay(img_t.cpu(), cam_np)

        fname = out_dir / f"gradcam_{label_name[cls]}_{counts[cls]+1}.png"
        overlay.save(fname)
        print(f"  Saved: {fname.name}  (class={label_name[cls]})")

        counts[cls] += 1
        if counts[0] >= n_samples and counts[1] >= n_samples:
            break

    print(f"  Grad-CAM done: {counts[0]} IDC + {counts[1]} ILC heatmaps")


# ── SHAP ─────────────────────────────────────────────────────────────────────

def run_shap(model: MHCVNet,
             samples: list,
             feature_names: list,
             out_dir: Path,
             device: torch.device,
             n_background: int = 20,
             n_explain: int = 10):
    """
    Compute SHAP values for clinical features.
    samples: list of (img_tensor, clin_tensor, label)
    """
    print("\n[SHAP] Computing clinical feature attributions ...")
    model.eval()

    # Use first sample image as fixed image for ClinicalSHAPWrapper
    fixed_img = samples[0][0].unsqueeze(0).to(device)  # [1,3,224,224]

    # Background: n_background random samples
    bg_clin = torch.stack([s[1] for s in samples[:n_background]]).to(device)
    # Explain: n_explain samples (mix IDC + ILC)
    ex_clin = torch.stack([s[1] for s in samples[:n_explain]]).to(device)

    shap_vals = explain_clinical_shap(
        model, bg_clin, ex_clin, fixed_img, feature_names
    )

    # shap_vals is list of [n_explain, d_in] arrays (one per class)
    # Use ILC class (index 1)
    ilc_shap = np.abs(shap_vals[1])          # [n_explain, d_in]
    mean_abs  = ilc_shap.mean(axis=0)        # [d_in]

    # Sort by importance
    order = np.argsort(mean_abs)[::-1]
    top20_names  = [feature_names[i] for i in order[:20]]
    top20_values = mean_abs[order[:20]]

    # ── Save CSV ──────────────────────────────────────────────────────────
    csv_path = out_dir / "shap_values.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv_module.writer(f)
        w.writerow(["feature", "mean_abs_shap"])
        for i in order:
            w.writerow([feature_names[i], f"{mean_abs[i]:.6f}"])
    print(f"  SHAP CSV saved: {csv_path.name}")

    # ── Bar chart ─────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 7))
        y_pos = np.arange(20)
        # Shorten long feature names
        short_names = [n[:45] + "..." if len(n) > 45 else n for n in top20_names]
        bars = ax.barh(y_pos, top20_values[::-1],
                       color=plt.cm.RdYlGn(np.linspace(0.2, 0.9, 20)))
        ax.set_yticks(y_pos)
        ax.set_yticklabels(short_names[::-1], fontsize=9)
        ax.set_xlabel("Mean |SHAP value|  (ILC attribution)", fontsize=11)
        ax.set_title("Top 20 Clinical Features — SHAP Attribution for ILC",
                     fontsize=12, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()

        chart_path = out_dir / "shap_top20.png"
        plt.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  SHAP chart saved: {chart_path.name}")

        # Print top 10
        print("\n  Top 10 ILC clinical features (by mean |SHAP|):")
        for rank, (name, val) in enumerate(zip(top20_names[:10], top20_values[:10]), 1):
            print(f"    {rank:2d}. {name:<55} |SHAP|={val:.4f}")

    except ImportError:
        print("  matplotlib not installed — skipping bar chart")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = get_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    print(f"Device: {device}")

    # ── Data dir ──────────────────────────────────────────────────────────
    if args.data_dir is None:
        args.data_dir = str(
            Path(__file__).resolve().parent.parent / "Prat 4"
        )
    data_dir    = Path(args.data_dir)
    DEMO_CSV    = data_dir / "Clinical_Demographic_Data.csv"
    TREAT_CSV   = data_dir / "Clinical_Treatment_Data.csv"
    PATCHES_DIR = data_dir / "MRI_and_SVS_Patches"
    TEST_CSV    = data_dir / "test_patients.csv"

    # ── Clinical preprocessing ────────────────────────────────────────────
    print("[1] Loading clinical data ...")
    patient_vectors, d_in, feature_names = preprocess_clinical(
        str(DEMO_CSV), str(TREAT_CSV)
    )
    print(f"    d_in={d_in}  features={len(feature_names)}")

    # ── Load test dataset ─────────────────────────────────────────────────
    print("[2] Loading test patches ...")
    test_ds = SVSPatchDataset(
        str(PATCHES_DIR), str(TEST_CSV), patient_vectors, augment=False
    )
    print(f"    {len(test_ds):,} items")

    # Collect n_samples IDC + n_samples ILC from test set
    samples_idc, samples_ilc = [], []
    for img_t, clin_t, label in test_ds:
        if label == 0 and len(samples_idc) < args.n_samples + 20:
            samples_idc.append((img_t, clin_t, label))
        elif label == 1 and len(samples_ilc) < args.n_samples + 20:
            samples_ilc.append((img_t, clin_t, label))
        if len(samples_idc) >= args.n_samples + 20 and \
           len(samples_ilc) >= args.n_samples + 20:
            break

    all_samples = samples_idc + samples_ilc
    print(f"    Collected: {len(samples_idc)} IDC + {len(samples_ilc)} ILC samples")

    # ── Load Visual model for Grad-CAM ────────────────────────────────────
    print(f"\n[3] Loading visual model: {args.visual_ckpt}")
    ckpt_vis = torch.load(args.visual_ckpt, map_location=device, weights_only=False)
    model_vis = MHCVNet(clinical_input_dim=d_in).to(device)
    missing, unexpected = model_vis.load_state_dict(ckpt_vis["model"], strict=False)
    if missing or unexpected:
        print(f"    [strict=False] missing={len(missing)}, unexpected={len(unexpected)} keys "
              f"(expected if checkpoint predates bottleneck MLP)")
    print(f"    Loaded (epoch {ckpt_vis['epoch']}, AUC={ckpt_vis['best_auc']:.4f})")

    run_gradcam(model_vis, all_samples, None, feature_names,
                out_dir, device, n_samples=args.n_samples)

    # ── Load Clinical model for SHAP ──────────────────────────────────────
    print(f"\n[4] Loading clinical model: {args.clinical_ckpt}")
    ckpt_clin = torch.load(args.clinical_ckpt, map_location=device, weights_only=False)
    model_clin = MHCVNet(clinical_input_dim=d_in).to(device)
    missing, unexpected = model_clin.load_state_dict(ckpt_clin["model"], strict=False)
    if missing or unexpected:
        print(f"    [strict=False] missing={len(missing)}, unexpected={len(unexpected)} keys")
    print(f"    Loaded (epoch {ckpt_clin['epoch']}, AUC={ckpt_clin['best_auc']:.4f})")

    run_shap(model_clin, all_samples, feature_names,
             out_dir, device,
             n_background=min(20, len(all_samples)),
             n_explain=min(10, len(all_samples)))

    print(f"\n✅  All outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
