#!/bin/bash
# Qwen3-Omni-30B-A3B UQ on the local 12 GB RTX 4070 via llama.cpp (quantised model).
#
# Default model: IQ2_M (imatrix, quantised from the ggml-org Q8_0), fully on the GPU, with an
# audio-only mmproj (vision tower stripped: frees ~0.6 GB). Measured 2026-11-18 on 150 random
# items of the 50k set: 0.50 s per (item, side), ~10x faster than Q4_K_M (5.4 s); vs Q4_K_M,
# chosen option agrees 90-94%, P(True) Spearman 0.83, dP(True) Pearson 0.66.
#
#   ./run_qwen3_llamacpp_local.sh server          # start llama-server only (unit qwen3-llama)
#   ./run_qwen3_llamacpp_local.sh stop            # stop server and run
#   ./run_qwen3_llamacpp_local.sh service         # long run (unit qwen3-run), see CONTEXT
#   ./run_qwen3_llamacpp_local.sh status
#
# Three experiments (qwen3_uq_benchmark.py --context, prompts in tool_context.py), all scored
# against the same original side (original audio only; computed once per OUTPUT_DIR):
#   CONTEXT=tool_only     1. the tool-applied audio only (default)
#   CONTEXT=before_after  2. original + tool-applied audio, "After applying the tool `x` ..., the audio is: <a>"
#   CONTEXT=agent         3. both audios inside the project's tool-calling agent transcript
#   CONTEXT=all           1, 2, 3 one after another (the server is restarted with each one's settings)
#   e.g.  CONTEXT=all ./run_qwen3_llamacpp_local.sh service
#         CONTEXT=all LIMIT=1000 ./run_qwen3_llamacpp_local.sh service   # first 1000 items, own OUTPUT_DIR
#
# The run is resumable (progress appended per batch); the service restarts the server and
# continues after a crash. Env: SUBSET_DIR (default: the 50k gated set), OUTPUT_DIR, LIMIT,
# QUANT (IQ2_M | IQ2_XS | Q2_K | IQ3_XXS | Q4_K_M), SAMPLES (0 = greedy + P(True) only), UBATCH
# (micro-batch, default 256), and per-context defaults you can override: PARALLEL (slots),
# CTX_PER_SLOT (tokens per slot) and NCMOE (MoE layers kept on CPU), for all contexts, or per
# context with SETTINGS_TOOL_ONLY / SETTINGS_BEFORE_AFTER / SETTINGS_AGENT="PARALLEL CTX NCMOE". CONTEXT may also be a list,
# e.g. CONTEXT="tool_only before_after". Longest prompts on the 50k
# set: tool_only ~470 tokens; text alone (measured on 3000 items) before_after <= 252, agent <= 3204
# (the system turn's 14-tool catalogue is ~3k, the same for every item, so llama.cpp reuses it per
# slot), plus two clips of up to ~30 s and ~43 s (time_stretch 0.7): before_after ~1.0k, agent ~4.0k.
# Measured 2026-12-10 (IQ2_M, desktop holding ~0.3-0.45 GB): with NCMOE=0 the server only fits
# 4 x 1536 tokens and one audio per request; two audios per request (before_after, agent) make the
# audio encoder's 554 MiB buffer fail (llama-server segfaults); one audio also fails once the desktop
# holds ~0.45 GB. Hence NCMOE=3 (3 MoE layers on the CPU) for every context: same setting for all.
#
# Progress: every REPORT_EVERY seconds (default 1800) and at each context's start/end the service
# appends a report with per-context progress, speed and estimated finish time to
# $OUTPUT_DIR/progress.log (uq_progress.py; unstarted contexts use $OUTPUT_DIR/speed_prior.json,
# s/unit from a pilot, if present). `status` prints a fresh one.
cd "$(dirname "$0")"
source ../local_env.sh || exit 1
GGUF_DIR=${GGUF_DIR:-$DATA_ROOT/models/Qwen3-Omni-30B-A3B-Instruct-GGUF}
QUANT=${QUANT:-IQ2_M}
if [ "$QUANT" = Q4_K_M ]; then MODEL_FILE=$GGUF_DIR/Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf
else MODEL_FILE=$GGUF_DIR/requant/q8im-$QUANT.gguf; fi
MMPROJ=${MMPROJ:-$GGUF_DIR/mmproj-Qwen3-Omni-30B-A3B-Instruct-Q8_0-audio-only.gguf}
USER_NCMOE=${NCMOE:-}
CONTEXT=${CONTEXT:-tool_only}
USER_PARALLEL=${PARALLEL:-}
USER_CTX_PER_SLOT=${CTX_PER_SLOT:-}
BIN=$DATA_ROOT/llama.cpp/build/bin
SRV_LOG=$DATA_ROOT/logs/qwen3_llama_server.log
TAG=Qwen3-Omni-30B-A3B-Instruct-$QUANT
SUBSET_DIR=${SUBSET_DIR:-$DATA_ROOT/datasets/audiomcq_strong_50k_tool_applied_ml40_gated}
OUTPUT_DIR=${OUTPUT_DIR:-$DATA_ROOT/exp/qwen3_llamacpp/$(basename "$SUBSET_DIR")_$QUANT${LIMIT:+_limit$LIMIT}}
RUN_LOG=$OUTPUT_DIR/run.log

[ "$CONTEXT" = all ] && CONTEXTS="tool_only before_after agent" || CONTEXTS=$CONTEXT
for c in $CONTEXTS; do
    case "$c" in tool_only | before_after | agent) ;;
    *) echo "CONTEXT must be tool_only, before_after, agent, a list of them, or all (got '$CONTEXT')"; exit 1 ;;
    esac
done

# Server sizing for one context: sets PARALLEL, CTX_PER_SLOT and NCMOE (user overrides win).
ctx_settings() {
    local par ctx nc
    case "$1" in
    tool_only) par=4; ctx=1536; nc=3 ;;
    before_after) par=4; ctx=1536; nc=3 ;;
    agent) par=2; ctx=4608; nc=3 ;;
    esac
    # Per-context override "PARALLEL CTX_PER_SLOT NCMOE", e.g. SETTINGS_AGENT="2 6144 4" (longer audio)
    local ov="SETTINGS_${1^^}"
    [ -n "${!ov:-}" ] && read -r par ctx nc <<<"${!ov}"
    PARALLEL=${USER_PARALLEL:-$par}
    CTX_PER_SLOT=${USER_CTX_PER_SLOT:-$ctx}
    NCMOE=${USER_NCMOE:-$nc}
}
ctx_settings "${CONTEXTS##* }"  # `server` alone: size for the last (largest) context requested

n_items() {  # items per side: LIMIT, or the subset size
    if [ -n "${LIMIT:-}" ]; then echo "$LIMIT"; return; fi
    "$PY" -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$SUBSET_DIR/tool_applied_subset.json"
}

report() {  # extra args go to uq_progress.py (e.g. --no-save)
    [ -n "${TOTAL:-}" ] || TOTAL=$(n_items)
    "$PY" uq_progress.py --output_dir "$OUTPUT_DIR" --tag "$TAG" --total "$TOTAL" --original_total "${N_ORIG:-$TOTAL}" \
        --contexts $CONTEXTS "$@" \
        | tee -a "$OUTPUT_DIR/progress.log"
}

n_orig() {  # original-side items: distinct manifest base_id among the first TOTAL items
    "$PY" -c "
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); ids = [i['id'] for i in json.load(open(d / 'tool_applied_subset.json'))][: int(sys.argv[2])]
m = d / 'manifest.json'
base = {r['id']: r.get('base_id') or r['id'] for r in json.load(open(m))} if m.exists() else {}
print(len({base.get(i, i) for i in ids}))" "$SUBSET_DIR" "$TOTAL"
}

server_up() { curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; }

start_server() {
    systemctl --user stop qwen3-llama 2>/dev/null
    for i in $(seq 1 30); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 1; done
    systemd-run --user --unit=qwen3-llama --collect -E LD_LIBRARY_PATH="$BIN" \
        "$BIN/llama-server" -m "$MODEL_FILE" --mmproj "$MMPROJ" \
        -ngl 99 --n-cpu-moe "$NCMOE" -c $((CTX_PER_SLOT * PARALLEL)) --parallel "$PARALLEL" -ub "${UBATCH:-256}" \
        -ctk q8_0 -ctv q8_0 -fa on --host 127.0.0.1 --port 8080 --log-file "$SRV_LOG" >/dev/null
    for i in $(seq 1 300); do
        server_up && return 0
        systemctl --user is-active -q qwen3-llama || { echo "server died on start"; return 1; }
        sleep 2
    done; return 1
}

run_once() {  # $1 = context
    "$PY" qwen3_uq_benchmark.py --backend llamacpp --concurrency "$PARALLEL" --batch_size 16 \
        --subset_dir "$SUBSET_DIR" --output_dir "$OUTPUT_DIR" --model "$TAG" --context "$1" \
        ${LIMIT:+--limit "$LIMIT"} \
        --uq_num_samples "${SAMPLES:-0}" --uq_p_true --no-uq_semantic_entropy
}

run_context() {  # $1 = context; fresh server with its settings, restarted after a crash
    ctx_settings "$1"
    systemctl --user stop qwen3-llama 2>/dev/null
    for attempt in $(seq 1 50); do
        echo "== $(date) $1 attempt $attempt ($QUANT, ncmoe $NCMOE, parallel $PARALLEL, ctx/slot $CTX_PER_SLOT)"
        server_up || start_server || { sleep 30; continue; }
        run_once "$1" && { echo "== $(date) $1 done"; return 0; }
        echo "== $(date) $1 run failed, restarting server"; systemctl --user stop qwen3-llama; sleep 10
    done; echo "== $(date) $1 FAILED after 50 attempts"; return 1
}

case "${1:-}" in
server) start_server && echo "server ready ($QUANT, parallel $PARALLEL, ctx/slot $CTX_PER_SLOT)" ;;
stop) systemctl --user stop qwen3-run qwen3-llama 2>/dev/null; echo stopped ;;
status)
    systemctl --user is-active qwen3-run qwen3-llama
    tr '\r' '\n' < "$RUN_LOG" 2>/dev/null | grep -E "it/s\]|s/it\]" | tail -1
    grep -E "attempt|restart|done|FAILED" "$RUN_LOG" 2>/dev/null | tail -3
    [ -d "$OUTPUT_DIR" ] && report --no-save >/dev/null && tail -n $(( $(echo $CONTEXTS | wc -w) + 1 )) "$OUTPUT_DIR/progress.log" ;;
service)
    mkdir -p "$OUTPUT_DIR"
    pass_env=()
    for v in LIMIT SAMPLES UBATCH REPORT_EVERY SETTINGS_TOOL_ONLY SETTINGS_BEFORE_AFTER SETTINGS_AGENT; do [ -n "${!v}" ] && pass_env+=(-E "$v=${!v}"); done
    [ -n "$USER_PARALLEL" ] && pass_env+=(-E "PARALLEL=$USER_PARALLEL")
    [ -n "$USER_CTX_PER_SLOT" ] && pass_env+=(-E "CTX_PER_SLOT=$USER_CTX_PER_SLOT")
    [ -n "$USER_NCMOE" ] && pass_env+=(-E "NCMOE=$USER_NCMOE")
    systemd-run --user --unit=qwen3-run --collect \
        -E SUBSET_DIR="$SUBSET_DIR" -E OUTPUT_DIR="$OUTPUT_DIR" -E QUANT="$QUANT" \
        -E CONTEXT="$CONTEXT" "${pass_env[@]}" "$PWD/$(basename "$0")" _loop
    echo "started qwen3-run ($CONTEXTS) -> $OUTPUT_DIR (log: $RUN_LOG)" ;;
_loop)
    mkdir -p "$OUTPUT_DIR"
    exec >>"$RUN_LOG" 2>&1
    TOTAL=$(n_items); N_ORIG=$(n_orig)
    ( while sleep "${REPORT_EVERY:-1800}"; do report; done ) &
    reporter=$!
    for c in $CONTEXTS; do
        report; run_context "$c" || { kill $reporter; report; exit 1; }
    done
    kill $reporter; report
    echo "== $(date) all done ($CONTEXTS)"; systemctl --user stop qwen3-llama; exit 0 ;;
*) echo "usage: [CONTEXT=tool_only|before_after|agent|all] $0 server|stop|status|service"; exit 1 ;;
esac
