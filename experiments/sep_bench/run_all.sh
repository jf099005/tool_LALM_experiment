#!/usr/bin/env bash
# Run every separation backend over the benchmark, one process per backend, then score.
# GPU etiquette: another experiment shares this 12 GB card, so before each backend we wait
# until the GPU has no other compute process and <1.5 GB in use, on two checks 60 s apart.
# Usage: bash experiments/sep_bench/run_all.sh [backend ...]   (LIMIT=n for a per-scenario subset,
#        OUT=dir to change the output dir)
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
source "$REPO/local_env.sh"
B="$DATA_ROOT/sep_bench"
OUT="${OUT:-$B/out}"
LIMIT="${LIMIT:-0}"
ENVS="$DATA_ROOT/conda_envs"
BACKENDS=("$@")
[ ${#BACKENDS[@]} -eq 0 ] && BACKENDS=(tiger_dnr demucs melband mossformer2 deepfilter audiosep sam_large sam_large_mapped sam_large_rerank sam_large_mapped_rerank)
mkdir -p "$OUT" "$B/logs"

gpu_free() {
    local apps used
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$apps" -eq 0 ] && [ "$used" -lt 1500 ]
}
wait_gpu() {
    local ok=0
    while true; do
        if gpu_free; then ok=$((ok + 1)); else ok=0; fi
        [ $ok -ge 2 ] && return
        [ $ok -eq 0 ] && echo "$(date +%T) GPU busy, waiting"
        sleep 60
    done
}

for be in "${BACKENDS[@]}"; do
    case $be in
        sam_large*) PY="$ENVS/sam_audio/bin/python" ;;
        deepfilter) PY="$ENVS/deepfilternet/bin/python" ;;
        *)          PY="$ENVS/sep_bench/bin/python" ;;
    esac
    wait_gpu
    echo "$(date +%T) start $be"
    PYTHONPATH="$REPO" nice -n 10 "$PY" "$REPO/experiments/sep_bench/run_backend.py" --backend "$be" \
        --data "$B/data" --out "$OUT" --ext "$B/ext" --weights "$B/weights" --limit "$LIMIT" \
        > "$B/logs/run_$be.log" 2>&1
    rc=$?
    echo "$(date +%T) end $be rc=$rc"
    tail -1 "$B/logs/run_$be.log"
done

ALL=$(ls -d "$OUT"/*/ 2>/dev/null | xargs -n1 basename | tr '\n' ' ')
CUDA_VISIBLE_DEVICES= "$ENVS/sep_bench/bin/python" "$REPO/experiments/sep_bench/evaluate.py" --data "$B/data" \
    --out "$OUT" --backends $ALL > "$B/logs/evaluate.log" 2>&1
echo "$(date +%T) all done; summary in $OUT/summary.md"
