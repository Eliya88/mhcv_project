"""
build_splits.py
---------------
Builds train/test patient-level splits for MHCV-Net training.

All TCGA-BRCA patients are cancer patients — no true Benign/Malignant
distinction exists at the patient level. Classification is therefore
defined over cancer subtypes. Two strategies are supported:

  LABEL_STRATEGY = 'histological'   (RECOMMENDED)
      0 = Infiltrating Ductal Carcinoma   (97 patients)
      1 = Infiltrating Lobular Carcinoma  (15 patients)
      Ratio ~6:1  |  Most directly visible in H&E patches
      This is the classic pathologist task from histology slides.

  LABEL_STRATEGY = 'molecular'
      0 = HR Positive  (ER+ or PR+)       (95 patients)
      1 = Triple Negative (ER- PR- HER2-) ( 9 patients)
      Ratio ~10:1  |  Clinically meaningful (treatment/prognosis)
      Research shows ER/PR status is partially predictable from H&E.

Split strategy:
    - PATIENT-LEVEL split — all patches of a patient stay in one set.
      Splitting at patch level would cause data leakage.
    - Stratified 80/20 — class proportions preserved in train and test.
    - Fixed random seed for reproducibility.

Outputs:
    Prat 4/train_patients.csv   — patient_id, label, n_patches
    Prat 4/test_patients.csv    — patient_id, label, n_patches
"""

import os
import csv
from collections import defaultdict

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE        = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Prat 4")
TREAT_CSV   = os.path.join(BASE, "Clinical_Treatment_Data.csv")
PATCHES_DIR = os.path.join(BASE, "MRI_and_SVS_Patches")
TRAIN_OUT   = os.path.join(BASE, "train_patients.csv")
TEST_OUT    = os.path.join(BASE, "test_patients.csv")

RANDOM_SEED    = 42
TEST_RATIO     = 0.20
LABEL_STRATEGY = 'histological'   # 'histological'  or  'molecular'


# ---------------------------------------------------------------------------
# Step 1 — Find patients who actually have SVS patches
# ---------------------------------------------------------------------------

def get_patients_with_patches(patches_dir):
    """
    Returns dict: patient_id (uppercase) → number of SVS .jpg patches.
    Skips MRI folders and empty SVS folders.
    """
    import re
    pattern = re.compile(r"^(TCGA-[A-Z0-9]+-[A-Z0-9]+)-.*SVS_patches$")
    result = {}

    for patient_dir in sorted(os.listdir(patches_dir)):
        patient_path = os.path.join(patches_dir, patient_dir)
        if not os.path.isdir(patient_path):
            continue
        for sub in os.listdir(patient_path):
            if "SVS_patches" not in sub or "_mri_processed" in sub:
                continue
            svs_dir = os.path.join(patient_path, sub)
            n_patches = sum(1 for f in os.listdir(svs_dir) if f.endswith(".jpg"))
            if n_patches == 0:
                continue
            match = pattern.match(sub)
            pid = match.group(1).upper() if match else patient_dir.upper()
            result[pid] = n_patches

    return result


# ---------------------------------------------------------------------------
# Step 2 — Derive molecular subtype label from Clinical_Treatment_Data.csv
# ---------------------------------------------------------------------------

def get_histological_labels(treat_csv):
    """
    RECOMMENDED label strategy.

    Returns dict: patient_id → label int
        0 = Infiltrating Ductal Carcinoma   (~97 patients)
        1 = Infiltrating Lobular Carcinoma  (~15 patients)

    Excluded: Mixed, Other, Unknown histological types.

    Rationale: histological type is the most directly visible feature
    in H&E patches — exactly what the CNN+ViT branches are designed to learn.
    """
    labels = {}
    with open(treat_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid  = row["bcr_patient_barcode"].strip().upper()
            h    = row["histological_type"].strip()
            if "Ductal" in h:
                labels[pid] = 0
            elif "Lobular" in h:
                labels[pid] = 1
            # Mixed / Other / Unknown → excluded
    return labels


def get_molecular_labels(treat_csv):
    """
    Alternative label strategy.

    Returns dict: patient_id → label int
        0 = HR Positive  (ER==Positive OR PR==Positive)       (~95 patients)
        1 = Triple Negative (ER- AND PR- AND HER2==Negative)  (~9 patients)

    Excluded: HER2-enriched, Equivocal/Indeterminate, Unknown.

    Rationale: clinically meaningful (treatment path, prognosis differ).
    Research shows ER/PR status has partial visual correlate in H&E.
    Warning: class imbalance is severe (~10:1).
    """
    labels = {}
    with open(treat_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid  = row["bcr_patient_barcode"].strip().upper()
            er   = row["er_status_by_ihc"].strip()
            pr   = row["pr_status_by_ihc"].strip()
            her2 = row["her2_status_by_ihc"].strip()

            if er == "Positive" or pr == "Positive":
                labels[pid] = 0   # HR Positive
            elif er == "Negative" and pr == "Negative" and her2 == "Negative":
                labels[pid] = 1   # Triple Negative
    return labels


def get_label_map(treat_csv, strategy):
    if strategy == 'histological':
        return get_histological_labels(treat_csv)
    elif strategy == 'molecular':
        return get_molecular_labels(treat_csv)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


# ---------------------------------------------------------------------------
# Step 3 — Stratified patient-level train/test split
# ---------------------------------------------------------------------------

def stratified_patient_split(patient_patch_counts, label_map, test_ratio, seed):
    """
    Splits patients into train/test sets while:
      - Keeping all patches of a patient in the same set (no leakage).
      - Maintaining class proportions (stratified by label).

    Returns:
        train_rows, test_rows — list of dicts with keys:
            patient_id, label, n_patches
    """
    import random
    random.seed(seed)

    # Group patients by label
    by_label = defaultdict(list)
    for pid, n in patient_patch_counts.items():
        if pid not in label_map:
            continue          # no clean label → skip
        label = label_map[pid]
        by_label[label].append({"patient_id": pid, "label": label, "n_patches": n})

    train_rows, test_rows = [], []

    for label, patients in sorted(by_label.items()):
        random.shuffle(patients)
        n_test = max(1, round(len(patients) * test_ratio))
        test_rows  += patients[:n_test]
        train_rows += patients[n_test:]

    return train_rows, test_rows


# ---------------------------------------------------------------------------
# Step 4 — Write CSV files + print summary
# ---------------------------------------------------------------------------

def write_split_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "label", "n_patches"])
        writer.writeheader()
        writer.writerows(rows)


def print_summary(name, rows):
    from collections import Counter
    if LABEL_STRATEGY == 'histological':
        label_names = {0: "Ductal", 1: "Lobular"}
    else:
        label_names = {0: "HR Positive", 1: "Triple Negative"}
    label_counts  = Counter(r["label"]    for r in rows)
    total_patches = sum(r["n_patches"]    for r in rows)
    print(f"\n  {name} ({len(rows)} patients | {total_patches:,} patches"
          f" | {total_patches*4:,} dataset items after ×4 quadrants):")
    for lbl in sorted(label_counts):
        pts = label_counts[lbl]
        pct = 100 * pts / len(rows)
        print(f"    label {lbl} ({label_names[lbl]}): {pts} patients ({pct:.0f}%)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  Building Train / Test Patient Splits")
    print("=" * 60)

    print("\n[1] Scanning SVS patches ...")
    patch_counts = get_patients_with_patches(PATCHES_DIR)
    print(f"    Patients with SVS patches : {len(patch_counts)}")

    print(f"\n[2] Deriving labels (strategy: {LABEL_STRATEGY}) ...")
    label_map = get_label_map(TREAT_CSV, LABEL_STRATEGY)
    labeled   = {pid: label_map[pid] for pid in patch_counts if pid in label_map}
    excluded  = len(patch_counts) - len(labeled)
    print(f"    Patients with clean label : {len(labeled)}")
    print(f"    Excluded (ambiguous/HER2+): {excluded}")

    from collections import Counter
    dist = Counter(labeled.values())
    if LABEL_STRATEGY == 'histological':
        print(f"    Ductal  (0)               : {dist[0]}")
        print(f"    Lobular (1)               : {dist[1]}")
    else:
        print(f"    HR Positive (0)           : {dist[0]}")
        print(f"    Triple Negative (1)       : {dist[1]}")

    print("\n[3] Stratified 80/20 patient-level split ...")
    train_rows, test_rows = stratified_patient_split(
        patch_counts, label_map,
        test_ratio=TEST_RATIO,
        seed=RANDOM_SEED,
    )

    print_summary("TRAIN", train_rows)
    print_summary("TEST",  test_rows)

    print("\n[4] Writing split files ...")
    write_split_csv(train_rows, TRAIN_OUT)
    write_split_csv(test_rows,  TEST_OUT)
    print(f"    train_patients.csv")
    print(f"    test_patients.csv")

    print("\n" + "=" * 60)
    print("  Split files written successfully.")
    print("=" * 60)
