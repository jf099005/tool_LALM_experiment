#!/bin/bash
# Local PC (RTX 4070 12 GB): the tool-context UQ experiment on MMAU test-mini (1000) and MMAR (999).
#   1. build_benchmark_tool_input.py: K distinct random tools per question (tool_config_local_ml.json)
#   2. gen_2nd_2_data/build_dataset.py: apply them -> $DATA_ROOT/datasets/bench_tools/<bench>_k<K>
#   3. Qwen2.5-Omni-3B (vLLM, bf16) and Qwen3-Omni IQ2_M (llama.cpp, run_qwen3_llamacpp_local.sh),
#      contexts tool_only, before_after, agent; the original side is scored once per question.
# Every step resumes where it stopped; finished steps are skipped.
#
#   K=3 ./run_benchmarks_local.sh service | status | stop
#   Env: K (default 1), BENCHES ("mmau mmar"), MODELS ("qwen25 qwen3"), SAMPLES (0: greedy + P(True))
set -e
cd "$(dirname "$0")"
source ../local_env.sh

K=${K:-1}
BENCHES=${BENCHES:-"mmau mmar"}
MODELS=${MODELS:-"qwen25 qwen3"}
CONTEXTS="tool_only before_after agent"
DS=$DATA_ROOT/datasets/bench_tools
EXP=$DATA_ROOT/exp/benchmarks
QWEN25=$DATA_ROOT/models/Qwen2.5-Omni-3B
GD=../tool_use_training/gen_2nd_2_data
UNIT=bench-uq
LOG=$DATA_ROOT/logs/${UNIT}_k${K}.log
# llama.cpp slots for audio up to 56 s x 1/0.7 (time_stretch) and two audios per prompt;
# sizes from the 2026-12-23 pilot (bench_pilot), "PARALLEL CTX_PER_SLOT NCMOE"
export SETTINGS_TOOL_ONLY=${SETTINGS_TOOL_ONLY:-"2 4096 3"}
export SETTINGS_BEFORE_AFTER=${SETTINGS_BEFORE_AFTER:-"2 4096 3"}
export SETTINGS_AGENT=${SETTINGS_AGENT:-"1 8192 3"}

set_dir() { echo "$DS/${1}_k${K}"; }

build() {  # $1 = mmau | mmar
    local d; d=$(set_dir "$1")
    [ -f "$d/.built" ] && return 0
    mkdir -p "$d"
    [ -f "$d/input.json" ] || $PY build_benchmark_tool_input.py --benchmark "$1" --k "$K" --seed 0 \
        --out "$d/input.json" | tee "$d/input_stats.json"
    local n; n=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$d/input.json")
    echo "== $(date) build $1: $n items"
    (cd "$GD" && $PY build_dataset.py --tool-config tool_config_local_ml.json --input-json "$d/input.json" \
        --num-samples "$n" --min-tools 1 --max-tools 1 --output-dir "$d" --seed 0 --workers 12 --no-copy-original)
    touch "$d/.built"
}

qwen25() {  # $1 = bench; vLLM in-process, retried on a crash (results resume)
    # vLLM 0.10.1 needs max_num_batched_tokens >= max_model_len here; per-context lengths fit audio up
    # to 80 s (Qwen2.5: 25 tokens/s) and the agent's ~3.2k-token tool catalogue (pilot 2026-12-23)
    local d out c a len; d=$(set_dir "$1"); out=$EXP/qwen25/$(basename "$d")
    for c in $CONTEXTS; do
        case "$c" in tool_only) len=4096 ;; before_after) len=6144 ;; agent) len=8192 ;; esac
        [ -f "$out/.done_$c" ] && continue
        for a in 1 2 3; do
            echo "== $(date) qwen25 $1 $c attempt $a"
            if PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY qwen3_uq_benchmark.py --backend vllm --model "$QWEN25" --tag Qwen2.5-Omni-3B \
                --subset_dir "$d" --output_dir "$out" --context "$c" \
                --tensor_parallel_size 1 --dtype bfloat16 --max_model_len "$len" --max_num_seqs 8 \
                --max_num_batched_tokens "$len" --gpu_memory_utilization 0.92 --batch_size 16 \
                --uq_num_samples "${SAMPLES:-0}" --uq_p_true --no-uq_semantic_entropy; then
                touch "$out/.done_$c"; break
            fi
            sleep 30
        done
    done
}

qwen3() {  # $1 = bench
    local d; d=$(set_dir "$1")
    SUBSET_DIR=$d OUTPUT_DIR=$EXP/qwen3/$(basename "$d") CONTEXT=all SAMPLES=${SAMPLES:-0} \
        ./run_qwen3_llamacpp_local.sh _loop
    echo "== $(date) qwen3 $1 finished (log: $EXP/qwen3/$(basename "$d")/run.log)"
}

run() {
    echo "== $(date) start K=$K benches=($BENCHES) models=($MODELS)"
    for b in $BENCHES; do build "$b"; done
    for m in $MODELS; do
        for b in $BENCHES; do "$m" "$b" || echo "== $(date) $m $b FAILED"; done
    done
    echo "== $(date) ALL DONE"
}

case "${1:-}" in
service)
    systemd-run --user --unit="$UNIT" --collect -E K="$K" -E BENCHES="$BENCHES" -E MODELS="$MODELS" \
        -E SAMPLES="${SAMPLES:-0}" -E PYTHONWARNINGS=ignore "$PWD/$(basename "$0")" _run
    echo "started $UNIT (log: $LOG)" ;;
_run) exec >>"$LOG" 2>&1; run ;;
status)
    systemctl --user is-active "$UNIT" || true
    grep -E "^== " "$LOG" 2>/dev/null | tail -4
    tr '\r' '\n' < "$LOG" 2>/dev/null | grep -E "it/s\]|s/it\]" | tail -1
    for b in $BENCHES; do
        r=$EXP/qwen3/$(basename "$(set_dir "$b")")/progress.log
        [ -f "$r" ] && { echo "-- qwen3 $b"; tail -4 "$r"; }
    done ;;
stop) systemctl --user stop "$UNIT" qwen3-run qwen3-llama 2>/dev/null; echo stopped ;;
*) echo "usage: K=<tools per question> $0 service|status|stop"; exit 1 ;;
esac
