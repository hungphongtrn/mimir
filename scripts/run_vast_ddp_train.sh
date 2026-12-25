#!/usr/bin/env bash
# Fast DDP launcher for 5x RTX 4090 Vast.ai box (~35 min training on ~1,200h dataset).
set -euo pipefail

REPO="${REPO:-hungphongtrn/mimir-multitoken-2hz}"
PRESET="${PRESET:-60m}"
MICRO_BS="${MICRO_BS:-48}"
LR="${LR:-5e-4}"
STEPS="${STEPS:-100000}"
MAX_MIN="${MAX_MIN:-35}"
OUT_DIR="${OUT_DIR:-checkpoints/vast_${PRESET}_1200h}"
PY="${PY:-python3}"

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=1

# Prefer /dev/shm tmpfs ONLY if >= 110 GB free; else fall back to /workspace/mimir_data
SHM_AVAIL_GB=$(df -BG /dev/shm | awk 'NR==2{gsub("G","",$4); print $4}')
if [ "${SHM_AVAIL_GB:-0}" -ge 110 ]; then
  DATA_DIR="/dev/shm/mimir_data"
else
  DATA_DIR="/workspace/mimir_data"
fi
echo "=== Downloading ${REPO} -> ${DATA_DIR} (/dev/shm free=${SHM_AVAIL_GB}GB) ==="
mkdir -p "$DATA_DIR"

$PY -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${REPO}',
    repo_type='dataset',
    local_dir='${DATA_DIR}',
    max_workers=16,
    allow_patterns=['*.pt', 'manifest.json'],
)
print('Download complete!')
"

N=$(nvidia-smi --list-gpus | wc -l)
echo "=== Launching torchrun DDP on ${N} GPU(s) | preset=${PRESET} micro_bs=${MICRO_BS} lr=${LR} max_wall=${MAX_MIN}m ==="
torchrun --nproc_per_node="$N" scripts/train_a100_multitoken.py \
  --preset "$PRESET" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --micro-bs "$MICRO_BS" \
  --grad-accum 1 \
  --lr "$LR" \
  --warmup 1000 \
  --steps "$STEPS" \
  --max-ram-gb 250 \
  --recompute-stats \
  --eval-every 1000 \
  --save-every 2000 \
  --max-wall-minutes "$MAX_MIN"
