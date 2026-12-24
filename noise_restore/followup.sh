#!/bin/bash
# Noise follow-up (followup.py), resumable:  systemd-run --user --unit=noise-followup --collect $PWD/followup.sh
cd "$(dirname "$0")"; source ../local_env.sh || exit 1
OUT=${OUT:-$DATA_ROOT/exp/noise_restore/pilot200}; exec >>"$OUT/followup.log" 2>&1
s() { echo "== $(date '+%F %T') $*"; }
s prep; "$PY" followup.py prep --out "$OUT" || exit 1
s audiosep; "$DATA_ROOT/conda_envs/sep_bench/bin/python" followup.py audiosep --out "$OUT" || exit 1
s blend; "$PY" followup.py blend --out "$OUT" || exit 1
for k in 1 2 3 4 5; do
    s "qa attempt $k"; curl -sf http://127.0.0.1:8080/health >/dev/null || ../uq/run_qwen3_llamacpp_local.sh server
    "$PY" qa.py --out "$OUT" --conditions $("$PY" followup.py conditions) && break
    systemctl --user stop qwen3-llama; sleep 10
done
systemctl --user stop qwen3-llama; "$PY" followup.py report --out "$OUT" && s "all done"
