"""
smoke_test.py
-------------
Minimal end-to-end run to verify the full pipeline works before
committing to a full cluster training job.

What this tests:
  1. Clinical CSV loading and preprocessing (preprocess_clinical)
  2. SVSPatchDataset with a tiny subset (N_PATIENTS x N_PATCHES_PER_PATIENT)
  3. DataLoader batching (batch_size=2)
  4. Full forward pass through CNN + ViT + Clinical MLP + FusionHead
  5. Loss computation (Weighted Cross-Entropy)
  6. Backward pass and parameter update (one optimiser step)
  7. Grad-CAM feature map shapes
  8. No shape mismatches, no NaN/Inf in loss or outputs

Settings (keep small — this is a CPU smoke test):
  N_PATIENTS_PER_CLASS : 2   (2 IDC + 2 ILC = 4 patients total)
  N_PATCHES_PER_PATIENT: 3   (3 patches x 4 quadrants = 12 items per patient)
  BATCH_SIZE           : 4   (one mini-batch only)
  N_STEPS              : 3   (three optimiser steps)
"""

import os
import csv
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE                  = os.environ.get(
    "MHCV_DATA_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Prat 4")
)
DEMO_CSV              = os.path.join(BASE, "Clinical_Demographic_Data.csv")
TREAT_CSV             = os.path.join(BASE, "Clinical_Treatment_Data.csv")
PATCHES_DIR           = os.path.join(BASE, "MRI_and_SVS_Patches")
TRAIN_CSV             = os.path.join(BASE, "train_patients.csv")

N_PATIENTS_PER_CLASS  = 2      # IDC patients + ILC patients
N_PATCHES_PER_PATIENT = 3      # patches to take from each patient
BATCH_SIZE            = 4      # items per batch (each patch → 4 quadrants)
N_STEPS               = 3      # number of optimiser steps
LR                    = 1e-4   # learning rate for smoke test


# ---------------------------------------------------------------------------
# Tiny dataset builder
# ---------------------------------------------------------------------------

class TinyDataset(torch.utils.data.Dataset):
    """
    Reads N_PATIENTS_PER_CLASS patients of each label from train_patients.csv,
    loads only N_PATCHES_PER_PATIENT patches per patient, splits each into
    4 quadrants → max items = N_PATIENTS_PER_CLASS * 2 * N_PATCHES * 4.
    """

    import re as _re
    _PATIENT_RE = _re.compile(r"^(TCGA-[A-Z0-9]+-[A-Z0-9]+)-.*SVS_patches$")

    def __init__(self, patches_dir, train_csv, patient_vectors,
                 n_per_class, n_patches, transform=None):
        from mhcv_net import split_patch_to_quadrants, QUADRANT_TRANSFORM
        self.transform  = transform or QUADRANT_TRANSFORM
        self.qsplit     = split_patch_to_quadrants
        self.samples    = []   # (path, q_idx, clin_vec, label)

        # Load train CSV and pick n_per_class patients per label
        by_label = {0: [], 1: []}
        with open(train_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                lbl = int(row["label"])
                if len(by_label[lbl]) < n_per_class:
                    by_label[lbl].append(row["patient_id"].strip().upper())

        selected_pids = set(by_label[0] + by_label[1])

        # Scan patches directory
        for patient_dir in sorted(os.listdir(patches_dir)):
            pid = patient_dir.strip().upper()
            if pid not in selected_pids:
                continue
            label = 0 if pid in by_label[0] else 1

            pdir = os.path.join(patches_dir, patient_dir)
            for sub in os.listdir(pdir):
                if "SVS_patches" not in sub or "_mri_processed" in sub:
                    continue
                svs_dir = os.path.join(pdir, sub)
                patches = sorted(f for f in os.listdir(svs_dir) if f.endswith(".jpg"))
                patches = patches[:n_patches]   # take only first N patches

                clin_vec = patient_vectors.get(pid)
                if clin_vec is None:
                    continue

                for patch_name in patches:
                    path = os.path.join(svs_dir, patch_name)
                    for q_idx in range(4):
                        self.samples.append((path, q_idx, clin_vec, label))

        print(f"TinyDataset: {len(self.samples)} items "
              f"({n_per_class}x2 patients x {n_patches} patches x 4 quadrants)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image
        path, q_idx, clin_vec, label = self.samples[idx]
        img       = Image.open(path).convert("RGB")
        quadrants = self.qsplit(img)
        img_t     = self.transform(quadrants[q_idx])
        return img_t, clin_vec, label


# ---------------------------------------------------------------------------
# Main smoke test
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  MHCV-Net Smoke Test")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    # ---- Step 1: Clinical preprocessing ------------------------------------
    print("[1] Loading clinical data ...")
    from mhcv_net import preprocess_clinical
    patient_vectors, d_in, feature_names = preprocess_clinical(DEMO_CSV, TREAT_CSV)
    print(f"    d_in            : {d_in}")
    print(f"    Patients loaded : {len(patient_vectors)}")

    # ---- Step 2: Tiny dataset ----------------------------------------------
    print("\n[2] Building tiny dataset ...")
    dataset = TinyDataset(
        PATCHES_DIR, TRAIN_CSV, patient_vectors,
        n_per_class=N_PATIENTS_PER_CLASS,
        n_patches=N_PATCHES_PER_PATIENT,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,    # 0 for smoke test (no multiprocessing overhead)
        pin_memory=False,
    )
    print(f"    Batches : {len(loader)}")

    # ---- Step 3: Model + optimiser -----------------------------------------
    print("\n[3] Instantiating MHCVNet ...")
    from mhcv_net import MHCVNet

    # Class weights to handle 2 IDC : 2 ILC (balanced here, but keep the API)
    # In real training these come from: n_total / (n_classes * n_per_class)
    class_weights = torch.tensor([1.0, 1.0], device=device)

    model = MHCVNet(
        clinical_input_dim=d_in,
        vit_trainable_blocks=2,
        class_weights=class_weights,
    ).to(device)

    # Only pass trainable parameters to the optimiser
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params     = sum(p.numel() for p in model.parameters())
    train_params     = sum(p.numel() for p in trainable_params)
    print(f"    Total params     : {total_params:,}")
    print(f"    Trainable params : {train_params:,}")

    optimiser = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=1e-4)

    # ---- Step 4: Training steps --------------------------------------------
    print(f"\n[4] Running {N_STEPS} optimiser steps ...")
    model.train()

    losses = []
    step   = 0
    t0     = time.time()

    for img_batch, clin_batch, label_batch in loader:
        if step >= N_STEPS:
            break

        img_batch   = img_batch.to(device)
        clin_batch  = clin_batch.to(device)
        label_batch = label_batch.to(device)

        # Forward
        logits = model(img_batch, clin_batch)          # [B, 2]
        loss   = model.criterion(logits, label_batch)  # scalar

        # Checks
        assert not torch.isnan(loss),  "NaN in loss!"
        assert not torch.isinf(loss),  "Inf in loss!"
        assert logits.shape == (img_batch.shape[0], 2)

        # Backward + update
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        elapsed = time.time() - t0
        losses.append(loss.item())
        preds   = logits.argmax(dim=1)
        correct = (preds == label_batch).sum().item()

        print(f"    step {step+1}/{N_STEPS}  "
              f"loss={loss.item():.4f}  "
              f"acc={correct}/{img_batch.shape[0]}  "
              f"time={elapsed:.1f}s")
        step += 1

    # ---- Step 5: Grad-CAM hook shapes (raw tensors) ------------------------
    print("\n[5] Grad-CAM hook check ...")
    fm = model.gradcam_feature_maps
    gd = model.gradcam_gradients
    assert fm is not None, "feature_maps not captured"
    assert gd is not None, "gradients not captured"
    print(f"    Feature maps : {tuple(fm.shape)}  (expect [B,1024,7,7])")
    print(f"    Gradients    : {tuple(gd.shape)}")

    # ---- Step 6: Grad-CAM heatmap computation ------------------------------
    print("\n[6] Grad-CAM heatmap ...")
    from mhcv_net import compute_gradcam

    # Fresh forward + backward so hooks capture a clean, reproducible batch
    model.train()
    img_gc, clin_gc, lbl_gc = next(iter(loader))
    img_gc  = img_gc.to(device)
    clin_gc = clin_gc.to(device)
    lbl_gc  = lbl_gc.to(device)

    optimiser.zero_grad()
    model.criterion(model(img_gc, clin_gc), lbl_gc).backward()

    cam  = compute_gradcam(
        model.gradcam_feature_maps,
        model.gradcam_gradients,
        target_size=(224, 224),
    )
    B_gc = img_gc.shape[0]
    assert cam.shape == (B_gc, 224, 224), f"CAM shape mismatch: {cam.shape}"
    assert not torch.isnan(cam).any(),    "NaN in Grad-CAM"
    assert cam.min() >= -1e-6,            "CAM below 0"
    assert cam.max() <= 1.0 + 1e-6,      "CAM above 1"
    print(f"    CAM shape  : {tuple(cam.shape)}  OK")
    print(f"    CAM range  : [{cam.min():.4f}, {cam.max():.4f}]  OK")
    print(f"    CAM finite : {torch.isfinite(cam).all().item()}  OK")

    # ---- Step 7: SHAP clinical attribution ---------------------------------
    print("\n[7] SHAP clinical attribution ...")
    from mhcv_net import explain_clinical_shap

    model.eval()
    background_clin = clin_gc[:2]   # [2, d_in]  — reference set
    explain_clin    = clin_gc[2:]   # [2, d_in]  — samples to explain
    fixed_img_shap  = img_gc[:1]    # [1, 3, 224, 224]

    shap_vals = explain_clinical_shap(
        model, background_clin, explain_clin, fixed_img_shap, feature_names
    )

    n_exp = explain_clin.shape[0]
    assert len(shap_vals) == 2,                         "Expected 2 output classes"
    assert shap_vals[0].shape == (n_exp, d_in),         f"Shape mismatch: {shap_vals[0].shape}"
    assert np.isfinite(shap_vals[0]).all(),              "Non-finite IDC SHAP values"
    assert np.isfinite(shap_vals[1]).all(),              "Non-finite ILC SHAP values"
    print(f"    SHAP classes : {len(shap_vals)}  (IDC=0, ILC=1)")
    print(f"    SHAP shape   : {shap_vals[0].shape}  [N_explain × d_in]  OK")
    print(f"    SHAP finite  : True  OK")

    # Top-5 clinical features driving ILC prediction
    mean_abs = np.abs(shap_vals[1]).mean(axis=0)   # [d_in]
    top5_idx = np.argsort(mean_abs)[::-1][:5]
    print(f"    Top-5 ILC clinical features (by mean |SHAP|):")
    for rank, i in enumerate(top5_idx, 1):
        name = feature_names[i] if (feature_names and i < len(feature_names)) else f"feat_{i}"
        print(f"      {rank}. {name:<55}  |SHAP|={mean_abs[i]:.4f}")

    # ---- Summary -----------------------------------------------------------
    total_time = time.time() - t0
    print(f"\n{'='*65}")
    print(f"  Smoke test PASSED in {total_time:.1f}s")
    print(f"  Losses over {N_STEPS} steps : {[round(l,4) for l in losses]}")
    print(f"  Grad-CAM heatmap    : shape {tuple(cam.shape)}, range [0,1]")
    print(f"  SHAP attributions   : shape {shap_vals[0].shape}, finite")
    print(f"{'='*65}")
    print()
    print("  Ready for cluster training.")
    print("  Next: run train.py with full dataset and GPU resources.")


if __name__ == "__main__":
    main()
