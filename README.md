# MHCV-Net: Multimodal Hybrid Clinical-Visual Architecture

Breast cancer histopathological subtype classification using TCGA-BRCA dataset.  
Classifies **Infiltrating Ductal Carcinoma (IDC, label=0)** vs **Infiltrating Lobular Carcinoma (ILC, label=1)** from H&E whole-slide image patches combined with clinical tabular data.

---

## Task & Dataset

| Property | Value |
|---|---|
| Dataset | TCGA-BRCA (Kaggle: breast-cancer-vision-and-genomic-fusion-ml-ready) |
| Patients | 112 labeled (90 train / 22 test, patient-level stratified split) |
| Class distribution | IDC: 78 train / 19 test · ILC: 12 train / 3 test (~6:1 imbalance) |
| Total patches | ~238,436 train items / ~60,828 test items (each patch → 4 quadrants) |
| Image format | H&E SVS patches, 512×512 px JPG |
| Clinical data | Demographics + Treatments CSVs (~284 features after preprocessing) |

### Why IDC vs ILC?
All TCGA-BRCA patients are cancer patients, so "cancer vs healthy" is not applicable.  
IDC (ductal) and ILC (lobular) are the two dominant histological subtypes and are **directly distinguishable in H&E staining** — making this a meaningful visual classification task.

> **Important:** The `histological_type` column in the clinical CSV directly encodes the IDC/ILC label and was **excluded** from features to prevent data leakage.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                        MHCV-Net                                │
│                                                                │
│  Image (512×512)                                               │
│       │                                                        │
│  split_patch_to_quadrants()  →  4 × 256×256                   │
│       │                                                        │
│  CenterCrop(224) + ImageNet Normalize                          │
│       │                                                        │
│  ┌────┴────────────┐   ┌──────────────────┐                   │
│  │  Branch A: CNN  │   │  Branch B: ViT   │                   │
│  │  DenseNet121    │   │  ViT-B/16        │                   │
│  │  F_CNN ∈ R¹⁰²⁴ │   │  F_ViT ∈ R⁷⁶⁸  │                   │
│  └────────┬────────┘   └────────┬─────────┘                   │
│           │                     │                              │
│           └──────────┬──────────┘                              │
│                      │                                         │
│  Clinical Vector (284 features)                                │
│       │                                                        │
│  ┌────┴──────────────────────────┐                             │
│  │  Branch C: Bottleneck MLP     │                             │
│  │  284→256→32→256→128           │                             │
│  │  F_clin ∈ R¹²⁸                │                             │
│  └────────┬──────────────────────┘                             │
│           │                                                     │
│  Concatenate [F_CNN ‖ F_ViT ‖ F_clin] = R¹⁹²⁰                  │
│       │                                                        │
│  FusionHead: 1920 → 512 → 128 → 2 logits                      │
│       │                                                        │
│  Output: IDC=0 / ILC=1                                         │
└────────────────────────────────────────────────────────────────┘
```

### Branch A — CNN (DenseNet121)
- Pretrained on ImageNet
- **Frozen**: features.denseblock1/2/3 + all transition layers
- **Trainable**: features.denseblock4 + features.norm5
- Output: 1024-dim feature vector (global average pool)
- Grad-CAM hooks on `norm5` for visual explainability

### Branch B — ViT (ViT-B/16)
- Pretrained on ImageNet
- **Frozen**: patch embedding + encoder blocks 0–9
- **Trainable**: encoder blocks 10–11 + encoder.ln (LayerNorm)
- Output: 768-dim CLS token feature vector

### Branch C — Clinical Bottleneck MLP
- Input: 284 features (min-max scaled continuous + one-hot categorical + binary drug flags)
- Architecture: `Linear(284→256) → ReLU → Dropout(0.3) → Linear(256→32) → ReLU → Dropout(0.2) → Linear(32→256) → ReLU → Dropout(0.3) → Linear(256→128) → ReLU`
- Bottleneck at dim=32 forces the network to compress clinical information, reducing overfitting and preventing the clinical branch from dominating the fusion
- Output: 128-dim clinical feature vector

### Fusion Head
- Input: concatenation of [F_CNN ‖ F_ViT ‖ F_clin] = 1920-dim
- Architecture: `Linear(1920→512) → ReLU → Dropout(0.4) → Linear(512→128) → ReLU → Dropout(0.3) → Linear(128→2)`
- Output: 2 logits (IDC / ILC)

---

## Ablation Modes

The `--mode` flag controls which branches are active. Inactive branches produce zero vectors:

| Mode | CNN | ViT | Clinical MLP | Use case |
|---|---|---|---|---|
| `full` | ✓ | ✓ | ✓ | Full multimodal model |
| `visual` | ✓ | ✓ | ✗ | Visual-only ablation |
| `clinical` | ✗ | ✗ | ✓ | Clinical-only ablation |
| `cnn_clinical` | ✓ | ✗ | ✓ | CNN + clinical |
| `vit_clinical` | ✗ | ✓ | ✓ | ViT + clinical |

Submit with a specific mode:
```bash
sbatch --export=ALL,MODE=visual ~/mhcv/submit.sh
sbatch --export=ALL,MODE=clinical ~/mhcv/submit.sh
```

---

## Image Preprocessing

Each 512×512 patch is split into **4 quadrants of 256×256**, then each quadrant is:
1. CenterCrop(224×224)
2. ToTensor
3. Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])

**Training augmentation** (applied only during training):
- RandomCrop(224)
- RandomHorizontalFlip
- RandomVerticalFlip
- RandomRotation(90°)
- ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05)

---

## Clinical Preprocessing

| Feature type | Columns | Processing |
|---|---|---|
| Continuous | age, days_to_diagnosis, days_to_follow_up | Min-Max scale to [0,1] |
| Categorical | race, gender, ER/PR/HER2 status, stage, etc. | One-Hot encoding |
| Binary drug flags | Drug_* columns (e.g. Drug_Tamoxifen) | Keep as-is (0/1) |

Total: **284 features** after preprocessing.

> **Data leakage prevention:** `histological_type` and `tumor_status` columns were removed — they directly encode the IDC/ILC label.

Patient-image matching is done by extracting the TCGA patient barcode (`TCGA-XX-XXXX`) from the folder name via regex.

---

## Training Details

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate (clinical/fusion) | 1e-4 |
| Learning rate (CNN/ViT) | 1e-5 (differential LR) |
| Weight decay | 1e-4 |
| Batch size | 128 |
| Epochs | 10 |
| Loss | Weighted CrossEntropyLoss (IDC=0.599, ILC=3.030) |
| LR scheduler | ReduceLROnPlateau (monitor: val AUC) |
| Gradient clipping | 1.0 |
| Mixed Precision | AMP (float16, CUDA) |
| Early stopping | patience=3, stop=5 |
| Warmup epochs | 3 (CNN+ViT frozen, only clinical+fusion trained) |

### Two-Stage Training
To prevent the clinical branch (higher LR=1e-4) from dominating the visual branches during early training:
1. **Warmup (epochs 0–2):** CNN and ViT are frozen. Only clinical MLP and fusion head train.
2. **Full training (epoch 3+):** All branches unfreeze and train with differential LRs.

### Differential Learning Rates
- CNN branch: `lr_pretrained = 1e-5`
- ViT branch: `lr_pretrained = 1e-5`
- Clinical MLP: `lr = 1e-4`
- Fusion head: `lr = 1e-4`

### Metrics
- AUC (ROC): primary metric for model selection
- F1-ILC: F1 score for the minority class at threshold=0.5
- F1-OPT: F1 score at the optimal threshold (computed via precision-recall curve)
- Balanced Accuracy

### Train/Test Split
- **Patient-level** stratified 80/20 split (prevents data leakage between patches of the same patient)
- 90 train patients / 22 test patients
- Split stored in: `train_patients.csv`, `test_patients.csv`

---

## Explainability (XAI)

Run `explain.py` (CPU-compatible, ~5 minutes):

```bash
python explain.py \
    --visual-ckpt   runs/<visual_run>/checkpoints/best.pt \
    --clinical-ckpt runs/<clinical_run>/checkpoints/best.pt \
    --data-dir      ~/data/Part_4 \
    --out-dir       xai_outputs \
    --n-samples     4
```

### Grad-CAM (Visual branch)
- Hook registered on DenseNet121's `norm5` layer
- Produces a heatmap of shape [B, 224, 224] highlighting discriminative image regions
- Overlaid on original H&E patch with jet colormap (alpha=0.45)
- Outputs: `gradcam_IDC_1..4.png`, `gradcam_ILC_1..4.png`

### SHAP (Clinical branch)
- `ClinicalSHAPWrapper` pre-caches CNN+ViT image features to isolate clinical branch
- Uses KernelExplainer on background samples
- Output: `shap_top20.png` (bar chart) + `shap_values.csv`

---

## Project Structure

```
mhcv/
├── mhcv_net.py        # Full architecture, dataset, preprocessing, XAI
├── train.py           # Training loop (AMP, metrics, checkpointing, ablation)
├── explain.py         # XAI: Grad-CAM heatmaps + SHAP feature attribution
├── build_splits.py    # Patient-level train/test split generation
├── smoke_test.py      # Fast CPU end-to-end sanity check
└── submit.sh          # SLURM job submission script (BGU cluster)

data/Part_4/
├── Clinical_Demographic_Data.csv
├── Clinical_Treatment_Data.csv
├── train_patients.csv
├── test_patients.csv
└── MRI_and_SVS_Patches/
    └── TCGA-XX-XXXX/
        └── TCGA-XX-XXXX-01Z-00-DX1SVS_patches/
            └── patch_x<col>_y<row>.jpg
```

---

## Cluster Setup (BGU SLURM)

### Environment
```bash
python -m venv ~/.venv
source ~/.venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install scikit-learn pandas pillow shap matplotlib
```

### Run smoke test (CPU, ~15 seconds)
```bash
MHCV_DATA_DIR=~/data/Part_4 python smoke_test.py
```

### Submit training jobs
```bash
# Full model (RTX 3090)
sbatch ~/mhcv/submit.sh

# Visual only
sbatch --export=ALL,MODE=visual ~/mhcv/submit.sh

# Clinical only (lighter — can use GTX 1080)
sbatch --export=ALL,MODE=clinical \
       --partition=gtx1080 --gres=gpu:gtx_1080:1 --mem=16G \
       ~/mhcv/submit.sh
```

### Monitor training
```bash
squeue --me
tail -f ~/mhcv/mhcvnet_train_<JOBID>.out
```

### Key SLURM settings
```
--partition=rtx3090
--gres=gpu:rtx_3090:1
--time=2:00:00
--mem=20G
--cpus-per-task=12
```

### XAI (CPU node)
```bash
sinteractive --part cpu --cpu 4 --mem 8 --time 0-0:30:00
source ~/.venv/bin/activate
cd ~/mhcv
python explain.py \
    --visual-ckpt   runs/<visual_run>/checkpoints/best.pt \
    --clinical-ckpt runs/<clinical_run>/checkpoints/best.pt \
    --data-dir      ~/data/Part_4 \
    --out-dir       xai_outputs \
    --n-samples     4
```

---

## Outputs

After training, results are saved to:
```
~/mhcv/runs/<timestamp>_job<JOBID>/
├── checkpoints/
│   ├── best.pt      # Best val AUC checkpoint
│   └── last.pt      # Last epoch checkpoint
└── metrics.csv      # Per-epoch: loss, acc, balanced_acc, AUC, F1-ILC, F1-OPT, threshold
```

XAI outputs:
```
~/mhcv/xai_outputs/
├── gradcam_IDC_1..4.png   # Grad-CAM overlays for IDC patches
├── gradcam_ILC_1..4.png   # Grad-CAM overlays for ILC patches
├── shap_top20.png          # Top-20 clinical features by |SHAP| value
└── shap_values.csv         # Full SHAP values for all 284 features
```

---

## Experimental Results

### Ablation Study (after leakage fix, corrected runs)

| Mode | Val AUC | F1-ILC (thr=0.5) | F1-OPT | Notes |
|---|---|---|---|---|
| Visual only | **0.8272** | 0.36 | — | Best performing branch |
| Clinical only | 0.7334 | 0.00 | 0.41* | Bottleneck MLP; weak signal |
| Full (multimodal) | 0.7247 | 0.00 | — | Modality imbalance issue |

*F1-OPT threshold=0 (predict all as ILC) — not a genuine improvement.

### Key Findings
1. **Visual branch dominates**: DenseNet121 + ViT achieve AUC=0.83 on H&E patches alone.
2. **Weak clinical signal**: ER/PR/HER2 logistic regression baseline gives AUC=0.58, confirming clinical features poorly distinguish IDC vs ILC.
3. **Modality imbalance**: Adding clinical data (LR=1e-4) alongside visual branches (LR=1e-5) degrades performance. The clinical branch trains faster and interferes with visual learning.
4. **Class imbalance**: Only 3 ILC patients in validation → F1-ILC=0 at default threshold. AUC remains informative.
5. **Data leakage (resolved)**: Early runs showed AUC=1.0 because `histological_type` encoded the label directly. Removed before final experiments.
