#!/bin/bash
# =============================================================================
#  submit.sh  —  SLURM submission script for MHCV-Net training (BGU cluster)
#
#  Usage:
#      sbatch submit.sh                          # full 20-epoch run
#      sbatch --export=ALL,RESUME=runs/.../last.pt submit.sh   # resume
#
#  Before first submission:
#      1. Edit PROJECT_DIR and DATA_DIR below.
#      2. Set up a Python env on the cluster (see "Environment setup" section).
#      3. sbatch submit.sh
# =============================================================================

#SBATCH --job-name=mhcvnet_train
#SBATCH --time=24:00:00          # 24 hours — enough for 20 epochs + buffer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8        # 8 cores for DataLoader workers
#SBATCH --mem=32G                # RAM — images loaded lazily per batch
#SBATCH --gres=gpu:rtx_3090:1             # 1 GPU (RTX 4090 = 24GB VRAM)
#SBATCH --partition=rtx3090      # BGU rtx3090 partition (14-day limit, 4 idle nodes)
#SBATCH --output=%x_%j.out       # mhcvnet_train_<jobid>.out  (in submit dir)
#SBATCH --error=%x_%j.err        # mhcvnet_train_<jobid>.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=eliyaoh@post.bgu.ac.il

# ── EDIT THESE PATHS ─────────────────────────────────────────────────────────
# Absolute path to the mhcv/ code directory on the cluster
PROJECT_DIR="$HOME/mhcv"

# Absolute path to the "Prat 4" data directory on the cluster
# (upload with: rsync -av "Prat 4/" user@cluster:~/data/Part_4/)
DATA_DIR="$HOME/data/Part_4"
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

echo "================================================================"
echo "  MHCV-Net Training — SLURM Job ${SLURM_JOB_ID}"
echo "  Node      : ${HOSTNAME}"
echo "  Partition : ${SLURM_JOB_PARTITION}"
echo "  CPUs      : ${SLURM_CPUS_PER_TASK}"
echo "  Start     : $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"
echo ""

cd "$PROJECT_DIR"

# ── Environment setup ────────────────────────────────────────────────────────
# Option A — virtualenv (recommended: create once on the cluster login node)
#
#   To create the environment on the cluster (run once before first sbatch):
#     module load python/3.11    # or whichever Python module BGU provides
#     python -m venv .venv
#     source ~/.venv/bin/activate
#     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
#     pip install scikit-learn pandas pillow shap
#
source ~/.venv/bin/activate

# Option B — conda (comment out Option A and uncomment these lines)
# module load anaconda/3
# conda activate mhcvnet

# ── Environment info ─────────────────────────────────────────────────────────
echo "Python  : $(python --version)"
echo "PyTorch : $(python -c 'import torch; print(torch.__version__, "| CUDA:", torch.cuda.is_available())')"
echo ""
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits
echo ""

# ── Resume support ───────────────────────────────────────────────────────────
# Pass RESUME=runs/.../last.pt via --export to resume from a checkpoint:
#   sbatch --export=ALL,RESUME=runs/<run_dir>/checkpoints/last.pt submit.sh
RESUME_ARG=""
if [[ -n "${RESUME:-}" ]]; then
    echo "Resuming from: ${RESUME}"
    RESUME_ARG="--resume ${RESUME}"
fi

# ── Launch training ──────────────────────────────────────────────────────────
python train.py \
    --data-dir     "$DATA_DIR"           \
    --output-dir   "$PROJECT_DIR/runs"   \
    --epochs       20                    \
    --batch-size   64                    \
    --lr           1e-4                  \
    --weight-decay 1e-4                  \
    --workers      8                     \
    --vit-blocks   2                     \
    --grad-clip    1.0                   \
    --patience     5                     \
    --early-stop   10                    \
    --seed         42                    \
    ${RESUME_ARG}

echo ""
echo "================================================================"
echo "  Job complete : $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================"
