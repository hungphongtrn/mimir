#!/usr/bin/env bash
# Multi-GPU Vast.ai launcher for Mimir 1,000h 4V+4A+1W extraction (<1h target).
# Auto-detects N GPUs via nvidia-smi and allocates FineVideo (500h), Speech (200h), Text (300h).
set -euo pipefail

REPO="${REPO:-hungphongtrn/mimir-multitoken-2hz}"
FV_TOTAL="${FV_TOTAL:-500}"
SP_TOTAL="${SP_TOTAL:-200}"
TX_TOTAL="${TX_TOTAL:-300}"
PY="${PY:-python3}"

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=1

N=$(nvidia-smi --list-gpus | wc -l)
echo "=== Mimir Vast.ai 1,000h Launcher: detected $N GPU(s) ==="
mkdir -p logs/vast_1000h

if [ "$N" -ge 6 ]; then
  FV_NW=$((N - 2))
  FV_PER=$(( (FV_TOTAL + FV_NW - 1) / FV_NW ))
  echo "Plan: GPUs 0..$((FV_NW - 1)) -> FineVideo (${FV_PER}h each), GPU ${FV_NW} -> Speech (${SP_TOTAL}h), GPU $((N - 1)) -> Text (${TX_TOTAL}h)"
  for ((g=0; g<FV_NW; g++)); do
    $PY scripts/extract_1000h_stream.py --source finevideo --target-hours "$FV_PER" --gpu "$g" --worker-id "$g" --num-workers "$FV_NW" --repo "$REPO" --dino-bs 256 --wavlm-bs 12 --decode-workers 10 > "logs/vast_1000h/gpu${g}_finevideo.log" 2>&1 &
  done
  $PY scripts/extract_1000h_stream.py --source speech --target-hours "$SP_TOTAL" --gpu "$FV_NW" --worker-id 0 --num-workers 1 --repo "$REPO" --wavlm-bs 16 > "logs/vast_1000h/gpu${FV_NW}_speech.log" 2>&1 &
  $PY scripts/extract_1000h_stream.py --source text --target-hours "$TX_TOTAL" --gpu "$((N - 1))" --worker-id 0 --num-workers 1 --repo "$REPO" > "logs/vast_1000h/gpu$((N - 1))_text.log" 2>&1 &

elif [ "$N" -ge 4 ]; then
  FV_NW=$((N - 1))
  FV_PER=$(( (FV_TOTAL + FV_NW - 1) / FV_NW ))
  echo "Plan: GPUs 0..$((FV_NW - 1)) -> FineVideo (${FV_PER}h each), GPU $((N - 1)) -> Speech (${SP_TOTAL}h) then Text (${TX_TOTAL}h)"
  for ((g=0; g<FV_NW; g++)); do
    $PY scripts/extract_1000h_stream.py --source finevideo --target-hours "$FV_PER" --gpu "$g" --worker-id "$g" --num-workers "$FV_NW" --repo "$REPO" --dino-bs 256 --wavlm-bs 12 --decode-workers 10 > "logs/vast_1000h/gpu${g}_finevideo.log" 2>&1 &
  done
  (
    $PY scripts/extract_1000h_stream.py --source speech --target-hours "$SP_TOTAL" --gpu "$((N - 1))" --worker-id 0 --num-workers 1 --repo "$REPO" --wavlm-bs 16
    $PY scripts/extract_1000h_stream.py --source text --target-hours "$TX_TOTAL" --gpu "$((N - 1))" --worker-id 0 --num-workers 1 --repo "$REPO"
  ) > "logs/vast_1000h/gpu$((N - 1))_speech_text.log" 2>&1 &

elif [ "$N" -ge 2 ]; then
  FV_PER=$(( (FV_TOTAL + 1) / 2 ))
  echo "Plan: GPU 0 -> FineVideo 0/2 (${FV_PER}h) + Speech (${SP_TOTAL}h), GPU 1 -> FineVideo 1/2 (${FV_PER}h) + Text (${TX_TOTAL}h)"
  (
    $PY scripts/extract_1000h_stream.py --source finevideo --target-hours "$FV_PER" --gpu 0 --worker-id 0 --num-workers 2 --repo "$REPO" --dino-bs 192 --wavlm-bs 8 --decode-workers 8
    $PY scripts/extract_1000h_stream.py --source speech --target-hours "$SP_TOTAL" --gpu 0 --worker-id 0 --num-workers 1 --repo "$REPO" --wavlm-bs 12
  ) > "logs/vast_1000h/gpu0.log" 2>&1 &
  (
    $PY scripts/extract_1000h_stream.py --source finevideo --target-hours "$FV_PER" --gpu 1 --worker-id 1 --num-workers 2 --repo "$REPO" --dino-bs 192 --wavlm-bs 8 --decode-workers 8
    $PY scripts/extract_1000h_stream.py --source text --target-hours "$TX_TOTAL" --gpu 1 --worker-id 0 --num-workers 1 --repo "$REPO"
  ) > "logs/vast_1000h/gpu1.log" 2>&1 &

else
  echo "Plan: 1 GPU sequential FineVideo -> Speech -> Text"
  $PY scripts/extract_1000h_stream.py --source finevideo --target-hours "$FV_TOTAL" --gpu 0 --worker-id 0 --num-workers 1 --repo "$REPO" --dino-bs 128 --wavlm-bs 8 --decode-workers 6 > "logs/vast_1000h/gpu0.log" 2>&1
  $PY scripts/extract_1000h_stream.py --source speech --target-hours "$SP_TOTAL" --gpu 0 --worker-id 0 --num-workers 1 --repo "$REPO" --wavlm-bs 8 >> "logs/vast_1000h/gpu0.log" 2>&1
  $PY scripts/extract_1000h_stream.py --source text --target-hours "$TX_TOTAL" --gpu 0 --worker-id 0 --num-workers 1 --repo "$REPO" >> "logs/vast_1000h/gpu0.log" 2>&1
fi

echo "All workers launched! Tail logs with: tail -f logs/vast_1000h/*.log"
wait
echo "=== ALL 1,000h EXTRACTION WORKERS COMPLETED ==="
