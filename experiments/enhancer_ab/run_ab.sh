#!/usr/bin/env bash
# A/B: UniPASE and RE-USE vs human_voice_enhance (DeepFilterNet3) on the 1,908 low-P items
# (base P(True) < 0.8) whose human_voice_enhance result already exists in lowp_rounds.
#   1. enhance each item's original audio with both models
#   2. score the enhanced audio with Qwen3-Omni IQ2_M (tool side only; base side is reused)
#   3. compare.py -> report.txt
# GPU etiquette: see gpu_phase.sh (start a phase only on an idle GPU, pause on a foreign process).
#   systemd-run --user --unit=enh-ab --same-dir bash experiments/enhancer_ab/run_ab.sh
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
source "$REPO/local_env.sh"
X="$DATA_ROOT/ml_eval"
AB="$X/ab"
EPY="$DATA_ROOT/conda_envs/ml_eval/bin/python"
TAG=Qwen3-Omni-30B-A3B-Instruct-IQ2_M
PHASE_DIR="$AB" PHASE_UNITS='enh-ab\.service|qwen3-llama\.service'
source "$REPO/uq/gpu_phase.sh"

[ -f "$AB/ncmoe" ] || echo 1 > "$AB/ncmoe"
for m in reuse unipase; do
    phase "enh_$m" true -- "$EPY" -W ignore "$REPO/experiments/enhancer_ab/run_enhancer.py" --model $m \
        --items "$AB/items.json" --out_dir "$AB/audio_$m" --ext "$X/ext" --weights "$X/weights" || exit 1
done
"$PY" "$REPO/experiments/enhancer_ab/compare.py" subsets | tee -a "$AB/status.log"
for m in reuse unipase; do
    phase "uq_$m" stop_llama -- bash -c "cd '$REPO/uq' && NCMOE=\$(cat '$AB/ncmoe') CTX_PER_SLOT=1024 \
        ./run_qwen3_llamacpp_local.sh server && '$PY' qwen3_uq_benchmark.py --backend llamacpp \
        --concurrency 4 --batch_size 16 --subset_dir '$AB/uq_$m' --output_dir '$AB/uq_$m' --model $TAG \
        --uq_num_samples 0 --uq_p_true --no-uq_semantic_entropy --sides tool_applied" || exit 1
done
"$PY" "$REPO/experiments/enhancer_ab/compare.py" report | tee -a "$AB/status.log"
log "all done (report: $AB/report.txt)"
