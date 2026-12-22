#!/bin/bash
# Low-P 50k version of export_and_push.sh: export the tool-sampling rounds on the 50k set
# (experiments/lowp_rounds/, Qwen3 base P(True) < 0.8; export_lowp_rounds.py), then upload the set
# (problem jsons + audio + per-item P(True)) to the cluster.
#
#   ./export_and_push_lowp.sh                    # all scored (question, round) pairs
#   ./export_and_push_lowp.sh 0.2                # only pairs with dP(True) >= 0.2
#   CORRECT=1 ./export_and_push_lowp.sh 0.2      # ... that are also correct with the tool
#   DRY_RUN=1 ./export_and_push_lowp.sh          # list what would be uploaded, upload nothing
#   REEXPORT=1 ./export_and_push_lowp.sh         # rebuild the export even if it already exists
#
# Step 1 writes $DATA_ROOT/exports/audiomcq50k_lowp_ptrue_lt0.8[_dp_ge<t>][_correct]/ (skipped
# when it is already there); step 2 rsyncs it to $REMOTE_EXPORT_ROOT on the cluster
# (cluster_paths.sh) and asks for your cluster password. Rerunning resumes an interrupted upload.
set -e
cd "$(dirname "$0")"
source ../../local_env.sh

MIN_DP=${1:-}
SET="audiomcq50k_lowp_ptrue_lt0.8"
args=()
if [ -n "${MIN_DP}" ]; then SET+="_dp_ge${MIN_DP}"; args+=(--min-dp "${MIN_DP}"); fi
if [ "${CORRECT:-0}" = 1 ]; then SET+="_correct"; args+=(--correct-after); fi
EXPORT_DIR="${DATA_ROOT}/exports/${SET}"

if [ -f "${EXPORT_DIR}/filter.json" ] && [ "${REEXPORT:-0}" != 1 ]; then
    echo "== 1/2 export: already exists -> ${EXPORT_DIR}  (REEXPORT=1 to rebuild)"
else
    echo "== 1/2 export -> ${EXPORT_DIR}"
    $PY export_lowp_rounds.py "${args[@]}" --export-dir "${EXPORT_DIR}"
fi

echo
echo "== 2/2 upload"
../../uq/push_exports_to_nano5.sh "${EXPORT_DIR}"
