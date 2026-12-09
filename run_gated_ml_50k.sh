#!/bin/bash
# Regenerate the ML-tool part of the 50k set with an LLM gate (see tool_use_training/gen_2nd_2_data/
# llm_tool_gate.py, plan_gated_ml_tools.py). Steps, each resumable / skipped when done:
#   plan   Qwen3-Omni IQ2_M (llama-server, text only) judges random (question, ML tool+params)
#          pairs; accept P(Yes) >= THRESHOLD, else resample; MAX_ATTEMPTS per slot, then
#          best-scored fallback. Chosen by eval_llm_gate.py (Qwen2.5-Omni-3B and forced choice lost).
#   build  apply the planned tools (SAM-Audio / DeepFilterNet / AudioSR envs; ~11-12 h)
#   merge  kept signal-tool part of the old 50k + new ML part -> $OUT
#
#   ./run_gated_ml_50k.sh service | status | stop
set -e
cd "$(dirname "$0")"
source ./local_env.sh
OLD=${DATA_ROOT}/datasets/audiomcq_strong_50k_tool_applied_ml40
OUT=${OUT:-${DATA_ROOT}/datasets/audiomcq_strong_50k_tool_applied_ml40_gated}
PLAN=${OUT}/plan
ML=${OUT}/ml_part
THRESHOLD=${THRESHOLD:-0.9}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-8}
N=${N:-20082}                  # ML items in the old 50k build
UNIT=gated-ml-50k
LOG=${DATA_ROOT}/logs/${UNIT}.log
GD=tool_use_training/gen_2nd_2_data
BIN=${DATA_ROOT}/llama.cpp/build/bin
GGUF=${DATA_ROOT}/models/Qwen3-Omni-30B-A3B-Instruct-GGUF/requant/q8im-IQ2_M.gguf

start_llm() {
    curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1 && return 0
    systemctl --user stop qwen3-llama 2>/dev/null || true
    systemd-run --user --unit=qwen3-llama --collect -E LD_LIBRARY_PATH="$BIN" "$BIN/llama-server" -m "$GGUF" \
        -ngl 99 -c 16384 --parallel 8 -ub 512 -ctk q8_0 -ctv q8_0 -fa on --host 127.0.0.1 --port 8080 \
        --log-file "${DATA_ROOT}/logs/qwen3_gate_server.log" >/dev/null
    for i in $(seq 1 300); do curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1 && return 0; sleep 2; done
    echo "llama-server did not come up" >&2; return 1
}

run() {
    mkdir -p "$OUT"
    if [ ! -f "$PLAN/input.json" ]; then
        echo "== plan $(date)"
        start_llm
        $PY $GD/plan_gated_ml_tools.py --pool "${DATA_ROOT}/datasets/audiomcq_all_94k/uq_subset.json" \
            --exclude_dataset "$OLD" --exclude_uq_subset "${DATA_ROOT}/datasets/audiomcq_strong_50k/uq_subset.json" \
            --n "$N" --backend llamacpp --model qwen3-omni-IQ2_M \
            --threshold "$THRESHOLD" --max_attempts "$MAX_ATTEMPTS" --with_answer --output_dir "$PLAN.tmp"
        rm -rf "$PLAN"; mv "$PLAN.tmp" "$PLAN"
    fi
    systemctl --user stop qwen3-llama 2>/dev/null || true   # the GPU goes to the ML tools now
    if [ ! -f "$ML/.built" ]; then
        echo "== build $(date)"
        $PY $GD/build_dataset.py --tool-config $GD/tool_config_local_ml.json --input-json "$PLAN/input.json" \
            --num-samples "$N" --min-tools 1 --max-tools 1 --output-dir "$ML" --seed 0 --workers 12
        touch "$ML/.built"
    fi
    echo "== merge $(date)"
    $PY $GD/merge_gated_dataset.py --old_dataset "$OLD" --ml_part "$ML" --out "$OUT" \
        --old_uq_subset "${DATA_ROOT}/datasets/audiomcq_strong_50k/uq_subset.json" --ml_plan "$PLAN/input.json"
    echo "== done $(date)"
}

case "${1:-}" in
service)
    systemd-run --user --unit="$UNIT" --collect -p Restart=on-failure -p RestartSec=60 \
        -E PYTHONWARNINGS=ignore "$PWD/$(basename "$0")" _run
    echo "started $UNIT (log: $LOG)" ;;
_run) exec >>"$LOG" 2>&1; run ;;
status)
    systemctl --user is-active "$UNIT" || true
    grep -E "^== |^round" "$LOG" 2>/dev/null | tail -4
    tr '\r' '\n' < "$LOG" 2>/dev/null | grep -E "^Phase|it/s\]|s/it\]" | tail -2 ;;
stop) systemctl --user stop "$UNIT"; echo stopped ;;
*) echo "usage: $0 service|status|stop"; exit 1 ;;
esac
