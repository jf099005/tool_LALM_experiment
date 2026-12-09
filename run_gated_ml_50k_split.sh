#!/bin/bash
# Takes over from run_gated_ml_50k.sh after its PLAN step, building the ML part in two random
# halves so a usable partial dataset (kept signal part + half A, representative tool mix) exists
# early; then half B and the full merge. Steps are resumable (markers).
#
#   ./run_gated_ml_50k_split.sh service | status | stop
#   ./run_gated_ml_50k_split.sh snapshot   # partial set NOW from half A's finished samples
#                                          # (run by the 08:45 timer if half A is not done yet)
set -e
cd "$(dirname "$0")"
source ./local_env.sh
OLD=${DATA_ROOT}/datasets/audiomcq_strong_50k_tool_applied_ml40
OLD_UQ=${DATA_ROOT}/datasets/audiomcq_strong_50k/uq_subset.json
OUT=${DATA_ROOT}/datasets/audiomcq_strong_50k_tool_applied_ml40_gated
PARTIAL=${DATA_ROOT}/datasets/audiomcq_strong_50k_tool_applied_ml40_gated_partial
PLAN=${OUT}/plan
A=${OUT}/ml_part_a
B=${OUT}/ml_part_b
UNIT=gated-ml-50k-split
LOG=${DATA_ROOT}/logs/${UNIT}.log
GD=tool_use_training/gen_2nd_2_data

build() {  # $1 input json, $2 output dir
    local n
    n=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$1")
    $PY $GD/build_dataset.py --tool-config $GD/tool_config_local_ml.json --input-json "$1" \
        --num-samples "$n" --min-tools 1 --max-tools 1 --output-dir "$2" --seed 0 --workers 12
    touch "$2/.built"
}

merge() {  # $1 out dir, rest: ML part dirs
    local out=$1; shift
    $PY $GD/merge_gated_dataset.py --old_dataset "$OLD" --old_uq_subset "$OLD_UQ" --ml_plan "$PLAN/input.json" \
        --out "$out" --ml_part "$@"
    $PY - "$out" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); (d / "ml_only").mkdir(exist_ok=True)
for n in ("manifest.json", "original_subset.json", "tool_applied_subset.json"):
    x = [r for r in json.loads((d / n).read_text(encoding="utf-8")) if r.get("part") == "gated_ml"]
    (d / "ml_only" / n).write_text(json.dumps(x, ensure_ascii=False, indent=1), encoding="utf-8")
print("ml_only:", len(x), "items")
EOF
}

run() {
    echo "== waiting for the plan $(date)"
    until [ -f "$PLAN/input.json" ]; do sleep 10; done
    if systemctl --user is-active --quiet gated-ml-50k; then
        systemctl --user stop gated-ml-50k   # its single full build is replaced by halves A/B
        echo "stopped gated-ml-50k after its plan step"
    fi
    systemctl --user stop qwen3-llama 2>/dev/null || true
    rm -rf "$OUT/ml_part"
    if [ ! -f "$PLAN/input_b.json" ]; then
        $PY - "$PLAN" <<'EOF'
import json, random, sys
from pathlib import Path
p = Path(sys.argv[1]); items = json.loads((p / "input.json").read_text(encoding="utf-8"))
idx = list(range(len(items))); random.Random(0).shuffle(idx); h = (len(items) + 1) // 2
for name, sel in (("input_a.json", sorted(idx[:h])), ("input_b.json", sorted(idx[h:]))):
    (p / name).write_text(json.dumps([items[i] for i in sel], ensure_ascii=False), encoding="utf-8")
print(f"split {len(items)} -> A {h}, B {len(items) - h}")
EOF
    fi
    [ -f "$A/.built" ] || { echo "== build A $(date)"; build "$PLAN/input_a.json" "$A"; }
    # complete-half-A partial set: made once (in $PARTIAL, or ${PARTIAL}_A_complete when an 08:45
    # snapshot already occupied $PARTIAL); a restart must not rewrite it under someone using it
    if [ ! -f "$PARTIAL/.done" ] && [ ! -f "${PARTIAL}_A_complete/.done" ]; then
        if [ -f "$PARTIAL/.snapshot" ]; then
            target=${PARTIAL}_A_complete   # don't overwrite a snapshot someone may be using
        else
            target=$PARTIAL
        fi
        echo "== partial set (kept + complete half A) -> $target $(date)"
        merge "$target" "$A"
        touch "$target/.done"
        echo "PARTIAL READY: $target $(date)"
    fi
    [ -f "$B/.built" ] || { echo "== build B $(date)"; build "$PLAN/input_b.json" "$B"; }
    echo "== full merge $(date)"
    merge "$OUT" "$A" "$B"
    echo "== ALL DONE $(date)"
}

snapshot() {
    exec >>"$LOG" 2>&1
    if [ -f "$PARTIAL/.done" ] || [ -f "${PARTIAL}_A_complete/.done" ]; then
        echo "snapshot: half A already complete, nothing to do $(date)"; return
    fi
    echo "== snapshot of half A's finished samples $(date)"
    $PY $GD/snapshot_build_progress.py --build_dir "$A" --input_json "$PLAN/input_a.json" --out "$OUT/ml_part_a_snapshot"
    rm -rf "$PARTIAL"
    merge "$PARTIAL" "$OUT/ml_part_a_snapshot"
    touch "$PARTIAL/.snapshot"
    echo "PARTIAL READY (snapshot): $PARTIAL $(date)"
}

case "${1:-}" in
service)
    systemd-run --user --unit="$UNIT" --collect -p Restart=on-failure -p RestartSec=60 \
        -E PYTHONWARNINGS=ignore "$PWD/$(basename "$0")" _run
    echo "started $UNIT (log: $LOG)" ;;
_run) exec >>"$LOG" 2>&1; run ;;
snapshot) snapshot ;;
status)
    systemctl --user is-active "$UNIT" || true
    grep -E "^== |^split|READY|stopped" "$LOG" 2>/dev/null | tail -6
    tr '\r' '\n' < "$LOG" 2>/dev/null | grep -E "^Phase|it/s\]|s/it\]" | grep -v DDIM | tail -2 ;;
stop) systemctl --user stop "$UNIT"; echo stopped ;;
*) echo "usage: $0 service|status|stop|snapshot"; exit 1 ;;
esac
