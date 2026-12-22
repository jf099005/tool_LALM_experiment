#!/usr/bin/env bash
# Low-P tool sampling on the 50k AudioMCQ set with Qwen3-Omni IQ2_M (llama.cpp), see lowp_helper.py.
#   1. base P(True) for the 10k originals the 40k run didn't score
#   2. r1: the original seed-0 tool draw for every low-P (P(True) < 0.8) item; extract/remove_target
#      rebuilt with the hybrid backend, other tools reuse the old audio/results
#   3. r2, r3, ...: fresh tool draws (seed r, no super_resolution) for the low-P items, as long as
#      time remains before DEADLINE; the last round is cut to the ids that fit
#   4. report.txt + lowp_results.jsonl
# GPU etiquette: see gpu_phase.sh (both the build and the UQ run resume where they left off).
#   systemd-run --user --unit=lowp-run --same-dir bash experiments/lowp_rounds/run_lowp_rounds.sh
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
source "$REPO/local_env.sh"
H="$REPO/experiments/lowp_rounds/lowp_helper.py"
W="$DATA_ROOT/exp/qwen3_llamacpp/lowp_rounds"
DS="$DATA_ROOT/datasets"
DEADLINE=$(date -d "${DEADLINE:-tomorrow 08:20}" +%s)
WORKERS=${WORKERS:-6}
TAG=Qwen3-Omni-30B-A3B-Instruct-IQ2_M
mkdir -p "$W"
[ -f "$W/ncmoe" ] || echo 1 > "$W/ncmoe"   # 1 MoE layer on CPU: fits next to ~0.5 GB of desktop VRAM
PHASE_DIR="$W" PHASE_UNITS='lowp-run\.service|qwen3-llama\.service' PHASE_TRIES=20
source "$REPO/uq/gpu_phase.sh"
phase_failed() {  # llama-server OOM (desktop VRAM varies): keep one more MoE layer on the CPU
    case $1 in uq_*) [ "$(cat "$W/ncmoe")" -lt 3 ] && echo $(( $(cat "$W/ncmoe") + 1 )) > "$W/ncmoe"
                     log "llama NCMOE -> $(cat "$W/ncmoe")" ;; esac
}

uq() {  # uq <subset dir> <side>: results land next to the subset (resumable)
    phase "uq_$(basename "$1")" stop_llama -- bash -c "cd '$REPO/uq' && NCMOE=\$(cat '$W/ncmoe') CTX_PER_SLOT=1024 \
        ./run_qwen3_llamacpp_local.sh server && \
        '$PY' qwen3_uq_benchmark.py --backend llamacpp --concurrency 4 --batch_size 16 --subset_dir '$1' \
        --output_dir '$1' --model $TAG --uq_num_samples 0 --uq_p_true --no-uq_semantic_entropy --sides $2"
}

build() {  # build <name> <config> <seed> <ids.json> <outdir>
    phase "build_$1" true -- bash -c "cd '$REPO/tool_use_training/stage3_mcq_rl' && '$PY' ../gen_2nd_2_data/build_dataset.py \
        --tool-config '$REPO/tool_use_training/gen_2nd_2_data/$2' --input-json '$DS/audiomcq_strong_50k/uq_subset.json' \
        --num-samples 50000 --min-tools 1 --max-tools 1 --output-dir '$5' --seed $3 --workers $WORKERS --only-ids '$4'"
}

finish() { "$PY" "$H" report >> "$W/status.log" 2>&1; log "all done (report: $W/report.txt)"; exit 0; }

log "=== start; deadline $(date -d @"$DEADLINE" '+%F %T')"
# 1. base P(True) for the unscored originals
uq "$W/base10k" original || finish
"$PY" "$H" lowp_ids | tee -a "$W/status.log"

# 2. round 1 (rebuild dir shares the seed/config of the earlier full rebuild, so its done items are reused)
R1B="$DS/audiomcq_strong_50k_tool_applied_ml40_hyb"
build r1 tool_config_local_ml.json 0 "$W/r1_rebuild_ids.json" "$R1B" || finish
"$PY" "$H" round_subset 1 "$R1B" | tee -a "$W/status.log"
uq "$W/r1" tool_applied || finish
"$PY" "$H" report > /dev/null

# 3. extra rounds while time allows
N=$("$PY" -c "import json;print(len(json.load(open('$W/lowp_ids.json'))))")
PER_ITEM=${PER_ITEM:-2.0}   # s per item for build+UQ, re-measured after each full round
for r in 2 3 4 5 6 7 8 9; do
    L=$(left)
    FIT=$("$PY" -c "print(min($N, int(0.9 * $L / $PER_ITEM)))")
    [ "$FIT" -lt $((N / 7)) ] && { log "r$r: only $FIT items fit in the time left; stopping"; break; }
    "$PY" -c "
import json, random
ids = json.load(open('$W/lowp_ids.json')); random.Random($r).shuffle(ids)
json.dump(ids[:$FIT], open('$W/r${r}_ids.json', 'w'))"
    log "r$r: $FIT/$N items (est ${PER_ITEM}s/item, $((L / 60)) min left)"
    T0=$(date +%s)
    OUT="$DS/audiomcq_strong_50k_lowp_r$r"
    build "r$r" tool_config_local_ml_nosr.json "$r" "$W/r${r}_ids.json" "$OUT"; brc=$?
    "$PY" "$H" round_subset "$r" "$OUT" | tee -a "$W/status.log"
    [ $brc -ne 0 ] && finish
    uq "$W/r$r" tool_applied || finish
    "$PY" "$H" report > /dev/null
    PER_ITEM=$("$PY" -c "print(round(max(0.5, ($(date +%s) - $T0) / $FIT), 3))")
done
finish
