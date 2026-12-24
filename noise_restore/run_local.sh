#!/bin/bash
# Small noise/restore experiment on the local PC (RTX 4070), see build.py / metrics.py / qa.py / analyze.py.
#   ./run_local.sh service [N]   # all steps in the background (systemd user unit noise-restore), N questions per benchmark
#   ./run_local.sh status | stop
# Every step skips finished work: after an interruption just run `service` again.
cd "$(dirname "$0")"; source ../local_env.sh || exit 1
N=${2:-100}
export OUT=${OUT:-$DATA_ROOT/exp/noise_restore/pilot$((N * 2))}
LOG=$OUT/run.log
step() { echo "== $(date '+%F %T') $*"; }
case "${1:-}" in
service) mkdir -p "$OUT"; systemd-run --user --unit=noise-restore --collect -E OUT="$OUT" "$PWD/run_local.sh" _run "$N" ;;
stop) systemctl --user stop noise-restore qwen3-llama ;;
status) systemctl --user is-active noise-restore qwen3-llama; grep '^==' "$LOG" | tail -4; tail -n 3 "$LOG" ;;
_run)
    exec >>"$LOG" 2>&1
    [ -f "$OUT/items.json" ] || { step select; "$PY" build.py select --out "$OUT" --n "$N" || exit 1; }
    [ -f "$OUT/corruption.json" ] || { step corrupt; "$PY" build.py corrupt --out "$OUT" || exit 1; }
    step restore; "$PY" build.py restore --out "$OUT" || exit 1
    step metrics; "$PY" metrics.py --out "$OUT" || exit 1
    for attempt in $(seq 1 10); do   # llama-server can die when the desktop takes GPU memory: restart and resume
        step "qa attempt $attempt"
        curl -sf http://127.0.0.1:8080/health >/dev/null || ../uq/run_qwen3_llamacpp_local.sh server
        "$PY" qa.py --out "$OUT" && { step "all done"; break; }
        systemctl --user stop qwen3-llama; sleep 10
    done
    systemctl --user stop qwen3-llama; "$PY" analyze.py --out "$OUT" ;;
*) echo "usage: $0 service [N] | status | stop"; exit 1 ;;
esac
