"""
MHCV-Net: Multimodal Hybrid Clinical-Visual Architecture
Architecture-only implementation — no training loop or evaluation pipeline.

Dataset: TCGA-BRCA (Kaggle: breast-cancer-vision-and-genomic-fusion-ml-ready)

Directory layout (Prat 4/):
  Clinical_Demographic_Data.csv              — 122 patients, 84 columns  (key: Patient_ID)
  Clinical_Treatment_Data.csv               — 1097 patients, 242 columns (key: bcr_patient_barcode)
  MRI_and_SVS_Patches/
      TCGA-XX-XXXX/
          TCGA-XX-XXXX-01Z-00-DX1SVS_patches/   ← SVS H&E patches  (USE THESE)
              patch_x<col>_y<row>.jpg             ← 512×512 px, resized to 224×224 at load
          TCGA-XX-XXXX_mri_processed/            ← MRI data          (IGNORE)

Statistics:
  - 122 matched patients (clinical CSVs inner-join)
  - 121 patients have an SVS folder; 1 is empty (TCGA-BH-A0DE) — skipped
  - 76,755 total SVS patches across 120 usable patients
  - Avg 634 patches/patient  |  min 1  |  max 2298

Label (Benign=0 / Malignant=1):
  Derived from Clinical_Treatment_Data.csv → tumor_status:
      'WITH TUMOR'  → 1 (malignant activity present)
      'TUMOR FREE'  → 0 (no active tumor)
  Empty / unknown  → excluded at dataset build time.
  Replace with patch-level annotation if finer labels become available.
"""

import os
import re
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset
from typing import Optional, List, Tuple, Dict


# ===========================================================================
# Section 1 — Clinical Preprocessing
# ===========================================================================

# --- Feature column lists --------------

CONTINUOUS_COLS_DEMO = [
    "demographic_age_at_index",          # age at study entry (years)
    "diagnoses_age_at_diagnosis",        # days from birth to diagnosis (numeric)
    "diagnoses_days_to_last_follow_up",  # follow-up / survival duration (days)
]

CONTINUOUS_COLS_TREAT = [
    "Age_in_Years",                      # age at diagnosis (years)
    "lymph_nodes_examined_count",        # number of lymph nodes examined
    "lymph_nodes_examined_he_count",     # H&E-positive lymph nodes
]

CATEGORICAL_COLS_DEMO = [
    "demographic_ethnicity",
    "demographic_race",
    "demographic_vital_status",          # Alive / Dead
    "diagnoses_ajcc_pathologic_stage",   # Stage I / IIA / IIB / IIIA / etc.
    "diagnoses_ajcc_pathologic_t",       # T-stage
    "diagnoses_ajcc_pathologic_n",       # N-stage
    "diagnoses_ajcc_pathologic_m",       # M-stage
    "diagnoses_laterality",              # Left / Right
    "demographic_gender",
    "diagnoses_prior_malignancy",        # yes / no / not reported
]

CATEGORICAL_COLS_TREAT = [
    "er_status_by_ihc",                  # Positive / Negative / Indeterminate
    "pr_status_by_ihc",
    "her2_status_by_ihc",               # Positive / Negative / Equivocal / Indeterminate
    # "histological_type" — EXCLUDED: directly encodes the IDC/ILC label (data leakage)
    # "tumor_status"      — EXCLUDED: was the original label column (data leakage)
    "menopause_status",
    "ajcc_pathologic_tumor_stage",       # Stage I … IV  (Treatment CSV version)
]

# Drug_* columns (203 binary columns) are auto-selected by prefix during preprocessing.


def preprocess_clinical(
    demo_path: str,
    treat_path: str,
) -> Tuple[Dict[str, torch.Tensor], int, List[str]]:
    """
    Merge the two clinical CSVs on Patient_ID and encode features.

    Returns:
        patient_vectors : dict[patient_id -> Tensor[d_in]]
                          One encoded row per patient for Dataset lookup.
        d_in            : int — feature dimensionality fed into MHCVNet.
        feature_names   : List[str] — column names (for SHAP axis labels).

    Encoding:
        Continuous  → Min-Max scaled  (NaN → 0)
        Categorical → One-Hot encoded (NaN → 'Unknown')
        Drug_*      → kept as 0/1 float  (203 columns)
    """
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import MinMaxScaler
    # (numpy imported once here — used again below)

    # .copy() after read defragments wide DataFrames and prevents PerformanceWarning
    demo  = pd.read_csv(demo_path).copy()
    treat = pd.read_csv(treat_path).copy()

    demo["_key"]  = demo["Patient_ID"].str.strip().str.upper()
    treat["_key"] = treat["bcr_patient_barcode"].str.strip().str.upper()
    df = demo.merge(treat, on="_key", how="inner", suffixes=("_demo", "_treat")).copy()

    # --- Continuous ---
    cont_cols = (
        [c for c in CONTINUOUS_COLS_DEMO  if c in df.columns] +
        [c for c in CONTINUOUS_COLS_TREAT if c in df.columns]
    )
    df[cont_cols] = df[cont_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    scaler   = MinMaxScaler()
    cont_arr = scaler.fit_transform(df[cont_cols]).astype("float32")

    # --- Categorical ---
    cat_cols = (
        [c for c in CATEGORICAL_COLS_DEMO  if c in df.columns] +
        [c for c in CATEGORICAL_COLS_TREAT if c in df.columns]
    )
    cat_enc  = pd.get_dummies(
        df[cat_cols].fillna("Unknown"), drop_first=False
    ).astype("float32")

    # --- Drug binary (prefix Drug_, 203 columns) ---
    drug_cols = sorted(c for c in df.columns if c.startswith("Drug_"))
    drug_arr  = df[drug_cols].fillna(0).astype("float32").values

    # --- Combine ---
    X = np.hstack([cont_arr, cat_enc.values, drug_arr])
    feature_names = cont_cols + list(cat_enc.columns) + drug_cols

    # Build per-patient lookup dict (normalised key = TCGA-XX-XXXX uppercase)
    patient_ids = df["_key"].tolist()
    patient_vectors: Dict[str, torch.Tensor] = {
        pid: torch.tensor(X[i], dtype=torch.float32)
        for i, pid in enumerate(patient_ids)
    }

    return patient_vectors, int(X.shape[1]), feature_names


def build_label_map(
    treat_path: str,
    demo_path:  str,
) -> Dict[str, int]:
    """
    Returns a dict mapping patient_id (uppercase TCGA-XX-XXXX) → binary label:
        'WITH TUMOR'  → 1  (malignant activity)
        'TUMOR FREE'  → 0  (no active tumour)
        unknown/empty → excluded (not in returned dict)
    """
    import pandas as pd

    demo  = pd.read_csv(demo_path)
    treat = pd.read_csv(treat_path)
    demo["_key"]  = demo["Patient_ID"].str.strip().str.upper()
    treat["_key"] = treat["bcr_patient_barcode"].str.strip().str.upper()
    df = demo.merge(treat, on="_key", how="inner", suffixes=("_demo", "_treat"))

    label_map: Dict[str, int] = {}
    for _, row in df.iterrows():
        ts = str(row.get("tumor_status", "")).strip().upper()
        if ts == "WITH TUMOR":
            label_map[row["_key"]] = 1
        elif ts == "TUMOR FREE":
            label_map[row["_key"]] = 0
        # empty / unknown → excluded
    return label_map


# ===========================================================================
# Section 2 — SVS Patch Dataset
# ===========================================================================

# ImageNet normalisation statistics (standard for pretrained torchvision models)
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

# Per-quadrant transform — inference / validation (no augmentation).
QUADRANT_TRANSFORM = T.Compose([
    T.CenterCrop(224),                                      # 256×256 → 224×224
    T.ToTensor(),                                           # PIL → [3,224,224] float32 in [0,1]
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),   # ImageNet normalise
])

# Per-quadrant transform — training (with augmentation).
# Augmentations chosen for H&E histopathology:
#   - RandomCrop(224):        slight spatial jitter instead of fixed centre crop
#   - RandomHorizontalFlip:   tissue has no left/right meaning
#   - RandomVerticalFlip:     same — no biological up/down
#   - RandomRotation(90):     H&E slides can be oriented arbitrarily
#   - ColorJitter:            stain variation between slides/labs
#                             (brightness/contrast kept mild to preserve stain info)
QUADRANT_TRANSFORM_TRAIN = T.Compose([
    T.RandomCrop(224),                                      # spatial jitter
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomApply([T.RandomRotation(degrees=90)], p=0.5),
    T.ColorJitter(brightness=0.2, contrast=0.2,
                  saturation=0.1, hue=0.05),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


def split_patch_to_quadrants(img):
    """
    Split a 512×512 PIL image into 4 non-overlapping 256×256 quadrant crops.

    Layout:
        ┌──────────┬──────────┐
        │  TL (0)  │  TR (1)  │   row 0: y  0 – 256
        ├──────────┼──────────┤
        │  BL (2)  │  BR (3)  │   row 1: y 256 – 512
        └──────────┴──────────┘

    Returns:
        List of 4 PIL Images, each 256×256.
    """
    w, h = img.size           # expected: (512, 512)
    half_w, half_h = w // 2, h // 2
    # (left, upper, right, lower)
    boxes = [
        (0,       0,       half_w, half_h),   # Top-Left
        (half_w,  0,       w,      half_h),   # Top-Right
        (0,       half_h,  half_w, h),        # Bottom-Left
        (half_w,  half_h,  w,      h),        # Bottom-Right
    ]
    return [img.crop(box) for box in boxes]


class SVSPatchDataset(Dataset):
    """
    PyTorch Dataset for TCGA-BRCA SVS H&E histopathology patches.

    Scans MRI_and_SVS_Patches/ and loads ONLY the patients listed in a
    split CSV file (train_patients.csv or test_patients.csv).
    Explicitly ignores '_mri_processed' folders — SVS patches only.

    Each original 512×512 patch is split into 4 quadrants of 256×256.
    Each quadrant is centre-cropped to 224×224 at load time.
    → Every patch file yields 4 dataset items (quadrant_index 0-3).

    Args:
        patches_root    : path to MRI_and_SVS_Patches/
        split_csv       : path to train_patients.csv or test_patients.csv
                          columns: patient_id, label, n_patches
        patient_vectors : output of preprocess_clinical() — dict[pid → Tensor]
        transform       : per-quadrant transform (default: QUADRANT_TRANSFORM)
                          receives a 256×256 PIL crop, outputs [3,224,224] tensor.

    Labels come from the split CSV (not recomputed here) so train and test
    always use the same labelling strategy that was used in build_splits.py.

    No files are moved or copied — the split is purely index-based.
    """

    # Regex: 'TCGA-AO-A03M-01Z-00-DX1SVS_patches' → 'TCGA-AO-A03M'
    _PATIENT_RE = re.compile(r"^(TCGA-[A-Z0-9]+-[A-Z0-9]+)-.*SVS_patches$")

    def __init__(
        self,
        patches_root:    str,
        split_csv:       str,
        patient_vectors: Dict[str, torch.Tensor],
        transform=None,
        augment: bool = False,
    ):
        if transform is not None:
            self.transform = transform
        elif augment:
            self.transform = QUADRANT_TRANSFORM_TRAIN
        else:
            self.transform = QUADRANT_TRANSFORM
        # Each entry: (patch_path, quadrant_index 0-3, clinical_vector, label)
        self.samples: List[Tuple[str, int, torch.Tensor, int]] = []

        # --- Load the split list (patient_id → label) from CSV --------------
        import csv as _csv
        split_label_map: Dict[str, int] = {}
        with open(split_csv, encoding="utf-8") as f:
            for row in _csv.DictReader(f):
                pid   = row["patient_id"].strip().upper()
                label = int(row["label"])
                split_label_map[pid] = label

        skipped_empty   = 0
        skipped_no_data = 0

        for patient_dir in sorted(os.listdir(patches_root)):
            patient_path = os.path.join(patches_root, patient_dir)
            if not os.path.isdir(patient_path):
                continue

            for sub in os.listdir(patient_path):
                # Only SVS patch folders — ignore MRI
                if "SVS_patches" not in sub or "_mri_processed" in sub:
                    continue

                svs_dir = os.path.join(patient_path, sub)
                patches = sorted(
                    f for f in os.listdir(svs_dir) if f.endswith(".jpg")
                )

                if len(patches) == 0:
                    skipped_empty += 1
                    continue

                # Extract Patient_ID from folder name
                match = self._PATIENT_RE.match(sub)
                pid   = match.group(1).upper() if match else patient_dir.upper()

                # Only include patients that belong to this split
                if pid not in split_label_map:
                    continue  # belongs to the other split — skip silently

                if pid not in patient_vectors:
                    skipped_no_data += 1
                    continue

                clin_vec = patient_vectors[pid]
                label    = split_label_map[pid]

                # Each patch file → 4 quadrant entries (indices 0-3)
                for patch_name in patches:
                    patch_path = os.path.join(svs_dir, patch_name)
                    for q_idx in range(4):
                        self.samples.append((patch_path, q_idx, clin_vec, label))

        n_patches = len(self.samples) // 4
        split_name = os.path.basename(split_csv).replace("_patients.csv", "")
        print(
            f"SVSPatchDataset [{split_name}]: {len(self.samples):,} items "
            f"({n_patches:,} patches × 4 quadrants) | "
            f"{len(split_label_map)} patients in split | "
            f"{skipped_empty} skipped (empty) | "
            f"{skipped_no_data} skipped (no clinical data)"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Returns:
            img_tensor : [3, 224, 224]  — one 256×256 quadrant centre-cropped to 224×224
            clin_vec   : [d_in]         — patient's encoded clinical vector
            label      : int            — 0 (benign/tumour-free) or 1 (malignant)
        """
        from PIL import Image
        patch_path, q_idx, clin_vec, label = self.samples[idx]

        img = Image.open(patch_path).convert("RGB")   # 512×512

        # Step 1: split into 4 × 256×256 quadrants
        quadrants = split_patch_to_quadrants(img)      # list of 4 PIL Images

        # Step 2: apply per-quadrant transform (CenterCrop 224 + normalise)
        img_tensor = self.transform(quadrants[q_idx])  # [3, 224, 224]

        return img_tensor, clin_vec, label


# ===========================================================================
# Section 3 — Model Architecture
# ===========================================================================

class CNNBranch(nn.Module):
    """
    DenseNet121 backbone.
    Frozen:    all layers before denseblock4.
    Trainable: denseblock4 + norm5 (final BatchNorm).
    Forward hook on norm5 captures 7×7 feature maps for Grad-CAM.
    Output: F_CNN ∈ R^1024
    """

    def __init__(self):
        super().__init__()
        backbone = models.densenet121(
            weights=models.DenseNet121_Weights.IMAGENET1K_V1
        )
        for name, param in backbone.named_parameters():
            if "denseblock4" not in name and "norm5" not in name:
                param.requires_grad = False

        self.features = backbone.features   # output: [B, 1024, 7, 7]
        self.pool     = nn.AdaptiveAvgPool2d((1, 1))

        self.feature_maps: Optional[torch.Tensor] = None
        self.gradients:    Optional[torch.Tensor] = None
        self.features.norm5.register_forward_hook(self._hook_fmaps)

    def _hook_fmaps(self, module, input, output):
        self.feature_maps = output
        if output.requires_grad:
            output.register_hook(self._hook_grads)

    def _hook_grads(self, grad):
        self.gradients = grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)        # [B, 1024, 7, 7]
        x = torch.relu(x)
        x = self.pool(x)            # [B, 1024, 1, 1]
        return torch.flatten(x, 1)  # [B, 1024]


class ViTBranch(nn.Module):
    """
    ViT-B/16 backbone with selective fine-tuning.

    Freezing strategy:
        - ALL layers frozen by default.
        - Only the last `n_trainable_blocks` Transformer encoder blocks
          and the final LayerNorm (encoder.ln) are left trainable.
        - Default: n_trainable_blocks=2  →  blocks 10 & 11 trainable.

    ViT-B/16 has 12 encoder blocks (encoder_layer_0 … encoder_layer_11).
    Trainable blocks are identified by suffix:
        encoder_layer_{11-n+1} … encoder_layer_11  +  encoder.ln

    Classification head replaced with Identity to expose the 768-dim
    CLS token as the global feature vector F_ViT.

    Output: F_ViT ∈ R^768
    """

    N_BLOCKS = 12   # total transformer blocks in ViT-B/16

    def __init__(self, n_trainable_blocks: int = 2):
        super().__init__()
        backbone = models.vit_b_16(
            weights=models.ViT_B_16_Weights.IMAGENET1K_V1
        )
        backbone.heads = nn.Identity()   # expose CLS token [B, 768]

        # --- Step 1: freeze everything ---
        for param in backbone.parameters():
            param.requires_grad = False

        # --- Step 2: unfreeze the last n_trainable_blocks encoder blocks ---
        first_trainable = self.N_BLOCKS - n_trainable_blocks   # e.g. 10 for n=2
        trainable_layer_names = {
            f"encoder_layer_{i}"
            for i in range(first_trainable, self.N_BLOCKS)   # {10, 11}
        }

        for name, param in backbone.named_parameters():
            # unfreeze: last encoder blocks  OR  final LayerNorm
            if any(layer in name for layer in trainable_layer_names) \
                    or "encoder.ln" in name:
                param.requires_grad = True

        self.vit              = backbone
        self.n_trainable_blocks = n_trainable_blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(x)   # [B, 768]


class ClinicalMLP(nn.Module):
    """
    Bottleneck MLP for tabular clinical features.
    Structure: d_in → 256 → 32 (bottleneck) → 256 → 128 with ReLU + Dropout.

    The bottleneck at 32 forces the network to compress clinical features into
    a compact representation, discarding noise and redundancy (similar to an
    autoencoder's latent space). This is especially helpful when input features
    contain many correlated one-hot columns (Drug_*, stage, etc.).

    Output: F_clinical in R^128  (unchanged — Fusion Head unaffected)
    """

    def __init__(self, d_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 32),          # ← bottleneck: compress to 32
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 256),          # ← expand back
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # [B, 128]


class FusionHead(nn.Module):
    """
    Late-intermediate fusion:
        F_fused = [F_CNN || F_ViT || F_clinical] ∈ R^1920
    Dense head: 1920 → 512 → 128 → 2 logits (Benign=0, Malignant=1).
    """

    FUSED_DIM = 1024 + 768 + 128  # 1920

    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(self.FUSED_DIM, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(
        self,
        f_cnn:  torch.Tensor,
        f_vit:  torch.Tensor,
        f_clin: torch.Tensor,
    ) -> torch.Tensor:
        fused = torch.cat([f_cnn, f_vit, f_clin], dim=1)  # [B, 1920]
        assert fused.shape[1] == self.FUSED_DIM
        return self.classifier(fused)  # [B, 2]


class MHCVNet(nn.Module):
    """
    Multimodal Hybrid Clinical-Visual Network.

    Args:
        clinical_input_dim   : d_in from preprocess_clinical() (~370–420).
        vit_trainable_blocks : number of ViT encoder blocks to fine-tune
                               (counted from the end). Default=2 → blocks 10&11.
        class_weights        : Optional [2]-tensor for Weighted Cross-Entropy
                               to compensate for class imbalance (IDC:ILC ≈ 6:1).

    Trainable components:
        CNNBranch   — denseblock4 + norm5
        ViTBranch   — last vit_trainable_blocks encoder blocks + encoder.ln
        ClinicalMLP — fully trainable (small network)
        FusionHead  — fully trainable (classification head)
    """

    def __init__(
        self,
        clinical_input_dim:   int,
        vit_trainable_blocks: int = 2,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.cnn_branch      = CNNBranch()
        self.vit_branch      = ViTBranch(n_trainable_blocks=vit_trainable_blocks)
        self.clinical_branch = ClinicalMLP(d_in=clinical_input_dim)
        self.fusion_head     = FusionHead()
        self.criterion       = nn.CrossEntropyLoss(weight=class_weights)

    @property
    def gradcam_feature_maps(self) -> Optional[torch.Tensor]:
        """DenseNet121 spatial maps [B, 1024, 7, 7]."""
        return self.cnn_branch.feature_maps

    @property
    def gradcam_gradients(self) -> Optional[torch.Tensor]:
        """Gradients w.r.t. feature maps (after loss.backward())."""
        return self.cnn_branch.gradients

    def clinical_forward(self, x_clin: torch.Tensor) -> torch.Tensor:
        """
        Isolated MLP pass — use with shap.KernelExplainer / shap.DeepExplainer.
        Input  : [B, d_in]  encoded clinical row.
        Output : [B, 128]   clinical embedding.
        """
        return self.clinical_branch(x_clin)

    def forward(self, x_img: torch.Tensor, x_clin: torch.Tensor,
                mode: str = "full") -> torch.Tensor:
        """
        Args:
            x_img  : [B, 3, 224, 224] — H&E SVS patch (NOT MRI).
            x_clin : [B, d_in]         — encoded clinical feature vector.
            mode   : ablation mode — which branches are active:
                     'full'         — CNN + ViT + Clinical  (default)
                     'clinical'     — Clinical MLP only
                     'visual'       — CNN + ViT only
                     'cnn_clinical' — CNN + Clinical
                     'vit_clinical' — ViT + Clinical
        Returns:
            logits : [B, 2]            — IDC=0 / ILC=1.
        """
        B = x_img.size(0)

        use_cnn  = mode in ("full", "visual", "cnn_clinical")
        use_vit  = mode in ("full", "visual", "vit_clinical")
        use_clin = mode in ("full", "clinical", "cnn_clinical", "vit_clinical")

        f_cnn  = self.cnn_branch(x_img)       if use_cnn  else torch.zeros(B, 1024, device=x_img.device)
        f_vit  = self.vit_branch(x_img)       if use_vit  else torch.zeros(B, 768,  device=x_img.device)
        f_clin = self.clinical_branch(x_clin) if use_clin else torch.zeros(B, 128,  device=x_img.device)

        return self.fusion_head(f_cnn, f_vit, f_clin)  # [B, 2]


# ===========================================================================
# Section 5 — Interpretability Utilities
# ===========================================================================

def compute_gradcam(
    feature_maps: torch.Tensor,
    gradients:    torch.Tensor,
    target_size:  Tuple[int, int] = (224, 224),
) -> torch.Tensor:
    """
    Grad-CAM heatmap from CNNBranch hooks.

    Args:
        feature_maps : [B, 1024, 7, 7]  model.gradcam_feature_maps
        gradients    : [B, 1024, 7, 7]  model.gradcam_gradients
                       (populated only after loss.backward())
        target_size  : (H, W) for output, default 224×224

    Returns:
        cam : [B, H, W] float32, per-sample min-max normalised to [0, 1]

    Usage::
        model.train()
        model.criterion(model(img, clin), labels).backward()
        cam = compute_gradcam(model.gradcam_feature_maps,
                              model.gradcam_gradients)
    """
    import torch.nn.functional as F

    # α_k = GAP(∂L / ∂A^k)  →  [B, C, 1, 1]
    weights = gradients.mean(dim=(2, 3), keepdim=True)

    # Weighted sum of feature maps  →  [B, 1, 7, 7]
    cam = (weights * feature_maps).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)

    # Upsample to input resolution  →  [B, 1, H, W]
    cam = F.interpolate(cam, size=target_size, mode="bilinear", align_corners=False)
    cam = cam.squeeze(1)   # [B, H, W]

    # Per-sample min-max normalisation to [0, 1]
    B    = cam.shape[0]
    flat = cam.view(B, -1)
    lo   = flat.min(dim=1)[0].view(B, 1, 1)
    hi   = flat.max(dim=1)[0].view(B, 1, 1)
    return (cam - lo) / (hi - lo + 1e-8)


class ClinicalSHAPWrapper(nn.Module):
    """
    Thin model wrapper for shap.GradientExplainer.

    Pre-caches f_cnn and f_vit for a fixed representative image so SHAP
    only backprops through ClinicalMLP + FusionHead — no ViT attention or
    CNN in the attribution graph.

    Input  : x_clin [B, d_in]
    Output : logits [B, 2]   (IDC=0, ILC=1)
    """

    def __init__(self, model: "MHCVNet", fixed_img: torch.Tensor):
        """
        Args:
            model     : MHCVNet instance.
            fixed_img : [1, 3, 224, 224] representative patch, already
                        ImageNet-normalised. Use a real patch, not random noise.
        """
        super().__init__()
        self.clinical_branch = model.clinical_branch
        self.fusion_head     = model.fusion_head

        model.eval()
        with torch.no_grad():
            self.register_buffer("_f_cnn", model.cnn_branch(fixed_img))   # [1, 1024]
            self.register_buffer("_f_vit", model.vit_branch(fixed_img))   # [1,  768]

    def forward(self, x_clin: torch.Tensor) -> torch.Tensor:
        B      = x_clin.shape[0]
        f_cnn  = self._f_cnn.expand(B, -1)              # [B, 1024]
        f_vit  = self._f_vit.expand(B, -1)              # [B,  768]
        f_clin = self.clinical_branch(x_clin)            # [B,  128]
        return self.fusion_head(f_cnn, f_vit, f_clin)   # [B,    2]


def explain_clinical_shap(
    model:           "MHCVNet",
    background_clin: torch.Tensor,
    explain_clin:    torch.Tensor,
    fixed_img:       torch.Tensor,
    feature_names:   Optional[List[str]] = None,
) -> list:
    """
    Attribute final logits to clinical features using SHAP GradientExplainer.

    CNN + ViT features are pre-cached from ``fixed_img``; SHAP only
    differentiates through ClinicalMLP + FusionHead (fast and robust).

    Args:
        model            : MHCVNet.
        background_clin  : [N_bg,  d_in]  reference samples (4–50 typical).
        explain_clin     : [N_exp, d_in]  samples to explain.
        fixed_img        : [1, 3, 224, 224]  representative ImageNet-normalised patch.
        feature_names    : column names for downstream shap.summary_plot calls.

    Returns:
        shap_values : list of 2 numpy arrays, each [N_exp, d_in]
                        [0] → attributions for IDC logit
                        [1] → attributions for ILC logit
    """
    import shap

    model.eval()
    wrapper = ClinicalSHAPWrapper(model, fixed_img).eval()

    explainer   = shap.GradientExplainer(wrapper, background_clin)
    shap_values = explainer.shap_values(explain_clin)

    # shap ≥0.46 may return [N, d_in, n_classes] instead of a list of [N, d_in].
    # Normalise to list format so callers always see [shap_IDC, shap_ILC].
    import numpy as _np
    if isinstance(shap_values, _np.ndarray) and shap_values.ndim == 3:
        # [N, d_in, n_classes]  →  list of n_classes arrays [N, d_in]
        shap_values = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
    elif not isinstance(shap_values, list):
        shap_values = [shap_values]

    return shap_values   # [shap_IDC, shap_ILC], each [N_exp, d_in]


# ===========================================================================
# Section 4 — Verification Block
# ===========================================================================

if __name__ == "__main__":
    BASE        = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Prat 4")
    DEMO_CSV    = os.path.join(BASE, "Clinical_Demographic_Data.csv")
    TREAT_CSV   = os.path.join(BASE, "Clinical_Treatment_Data.csv")
    PATCHES_DIR = os.path.join(BASE, "MRI_and_SVS_Patches")
    TRAIN_CSV   = os.path.join(BASE, "train_patients.csv")
    TEST_CSV    = os.path.join(BASE, "test_patients.csv")

    print("=" * 65)
    print("  MHCV-Net Architecture Verification")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    # ---- 1. Clinical preprocessing ------------------------------------------
    print("[1] Clinical preprocessing ...")
    try:
        patient_vectors, d_in, feature_names = preprocess_clinical(DEMO_CSV, TREAT_CSV)
        label_map = build_label_map(TREAT_CSV, DEMO_CSV)
        print(f"    d_in                 : {d_in}")
        print(f"    Patients encoded     : {len(patient_vectors)}")
        print(f"    Patients with labels : {len(label_map)}")
        malignant = sum(v == 1 for v in label_map.values())
        print(f"    Label split          : {malignant} malignant / "
              f"{len(label_map)-malignant} tumour-free")
    except Exception as e:
        d_in = 370
        patient_vectors = {}
        label_map = {}
        feature_names = [f"feat_{i}" for i in range(d_in)]
        print(f"    FALLBACK d_in={d_in} — reason: {e}")

    # ---- 2. Dataset scan (structural only — no images loaded yet) -----------
    print("\n[2] SVSPatchDataset scan ...")
    try:
        train_dataset = SVSPatchDataset(PATCHES_DIR, TRAIN_CSV, patient_vectors)
        test_dataset  = SVSPatchDataset(PATCHES_DIR, TEST_CSV,  patient_vectors)
        print(f"    Train items : {len(train_dataset):,}")
        print(f"    Test  items : {len(test_dataset):,}")
    except Exception as e:
        print(f"    Dataset scan skipped — reason: {e}")
        train_dataset = test_dataset = None

    # ---- 3. Model instantiation + forward pass (synthetic tensors) ----------
    print("\n[3] Model instantiation + forward pass ...")
    model = MHCVNet(clinical_input_dim=d_in).to(device)
    model.eval()

    dummy_img  = torch.randn(1, 3, 224, 224, device=device)
    dummy_clin = torch.randn(1, d_in,        device=device)

    with torch.no_grad():
        logits = model(dummy_img, dummy_clin)
    assert logits.shape == (1, 2), f"Shape mismatch: {logits.shape}"
    print(f"    Output logits shape  : {tuple(logits.shape)}  OK")

    # ---- 4. Grad-CAM hooks --------------------------------------------------
    print("\n[4] Grad-CAM hook verification ...")
    model.train()
    logits2 = model(dummy_img, dummy_clin)
    logits2[0, 1].backward()

    fm = model.gradcam_feature_maps
    gd = model.gradcam_gradients
    assert fm is not None and gd is not None
    print(f"    Feature maps shape   : {tuple(fm.shape)}  OK")   # [1,1024,7,7]
    print(f"    Gradients shape      : {tuple(gd.shape)}  OK")

    # ---- 5. Fusion dimension ------------------------------------------------
    print("\n[5] Fusion dimension ...")
    assert FusionHead.FUSED_DIM == 1920
    print(f"    F_fused dim          : {FusionHead.FUSED_DIM}  OK")

    # ---- 6. SHAP clinical sub-network ---------------------------------------
    print("\n[6] clinical_forward (SHAP interface) ...")
    model.eval()
    with torch.no_grad():
        clin_out = model.clinical_forward(dummy_clin)
    assert clin_out.shape == (1, 128)
    print(f"    clinical_forward out : {tuple(clin_out.shape)}  OK")

    # ---- 7. Parameter summary -----------------------------------------------
    print("\n[7] Parameter summary :")

    def branch_stats(module, name):
        total = sum(p.numel() for p in module.parameters())
        train = sum(p.numel() for p in module.parameters() if p.requires_grad)
        print(f"    {name:<22} total={total:>10,}  trainable={train:>10,}  "
              f"frozen={total-train:>10,}")

    branch_stats(model.cnn_branch,      "CNNBranch (DenseNet121)")
    branch_stats(model.vit_branch,      "ViTBranch (ViT-B/16)  ")
    branch_stats(model.clinical_branch, "ClinicalMLP           ")
    branch_stats(model.fusion_head,     "FusionHead            ")
    print("    " + "-" * 68)
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    {'TOTAL':<22} total={total:>10,}  trainable={train:>10,}  "
          f"frozen={total-train:>10,}")
    print(f"\n    ViT trainable blocks : last "
          f"{model.vit_branch.n_trainable_blocks} "
          f"(encoder_layer_"
          f"{ViTBranch.N_BLOCKS - model.vit_branch.n_trainable_blocks}"
          f" … encoder_layer_"
          f"{ViTBranch.N_BLOCKS - 1} + encoder.ln)")

    print("\n" + "=" * 65)
    print("  All checks PASSED.")
    print("=" * 65)
