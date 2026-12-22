#!/bin/bash
# Copy item sets / datasets from this PC to the cluster. Run it yourself: the cluster login asks
# for your password (and OTP) -- once per run (one shared SSH connection).
#
#   ./push_exports_to_nano5.sh                       # every exported set under $DATA_ROOT/exports
#   ./push_exports_to_nano5.sh p_true_delta_ge0.1    # one exported set (name under $DATA_ROOT/exports, or a path)
#   ./push_exports_to_nano5.sh audiomcq_strong_50k_tool_applied_ml40_gated_partial
#                                                    # a dataset (name under $DATA_ROOT/datasets, or a path)
#   ./push_exports_to_nano5.sh $DATA_ROOT/datasets/audiomcq_strong_50k_tool_applied_ml40_gated_partial/ml_only
#                                                    # just its ML-only subsets (and only their audio)
#   DRY_RUN=1 ./push_exports_to_nano5.sh ...         # show what would be copied, copy nothing
#
# Two kinds of input:
#   exported set  self-contained (uq_threshold_confusion.py --export-dir; has filter.json): copied as
#                 is to $REMOTE_EXPORT_ROOT/<name>/; qwen3_uq_benchmark.py re-roots its audio paths.
#   dataset       jsons whose audio lives elsewhere under $DATA_ROOT (e.g. a merged/partial build):
#                 only the audio the subsets use is sent, mirrored at the same relative path under
#                 $REMOTE_DATA_ROOT (cluster_paths.sh), and the jsons are rewritten to those remote
#                 paths and placed at $REMOTE_DATA_ROOT/<their relative path>. Audio already on the
#                 cluster is skipped, so pushing the full set after a partial one only sends the rest.
# rsync only sends what's missing or changed, so rerunning after an interrupted copy resumes it.
set -e
cd "$(dirname "$0")"
source ../local_env.sh
source ../cluster_paths.sh

LOCAL_EXPORT_ROOT=${LOCAL_EXPORT_ROOT:-${DATA_ROOT}/exports}
LOCAL_DATASET_ROOT=${LOCAL_DATASET_ROOT:-${DATA_ROOT}/datasets}

exports=(); datasets=()
if [ $# -eq 0 ]; then
    for d in "${LOCAL_EXPORT_ROOT}"/*/; do [ -f "$d/original_subset.json" ] && exports+=("${d%/}"); done
else
    for a in "$@"; do
        if [ -d "$a" ]; then s=$(realpath "$a")
        elif [ -d "${LOCAL_EXPORT_ROOT}/${a%/}" ]; then s="${LOCAL_EXPORT_ROOT}/${a%/}"
        elif [ -d "${LOCAL_DATASET_ROOT}/${a%/}" ]; then s="${LOCAL_DATASET_ROOT}/${a%/}"
        else echo "Not found: $a (looked in ${LOCAL_EXPORT_ROOT} and ${LOCAL_DATASET_ROOT})" >&2; exit 1; fi
        [ -f "$s/original_subset.json" ] && [ -f "$s/tool_applied_subset.json" ] \
            || { echo "No original/tool_applied_subset.json in $s" >&2; exit 1; }
        if [ -f "$s/filter.json" ]; then exports+=("$s"); else datasets+=("$s"); fi
    done
fi
[ $(( ${#exports[@]} + ${#datasets[@]} )) -gt 0 ] || { echo "Nothing to copy" >&2; exit 1; }

remote="${REMOTE_USER}@${REMOTE_HOST}"
# One SSH connection for every rsync below -> one password/OTP prompt.
CM="${HOME}/.ssh/cm-push-%r@%h:%p"
SSH="ssh -o ControlMaster=auto -o ControlPath=${CM} -o ControlPersist=20m"
opts=(-a -h --partial --info=progress2,stats1 -e "$SSH")
[ "${DRY_RUN:-0}" = 1 ] && opts+=(--dry-run)

if [ ${#exports[@]} -gt 0 ]; then
    echo "== exported sets -> ${remote}:${REMOTE_EXPORT_ROOT}/"
    for s in "${exports[@]}"; do echo "  $(basename "$s")  ($(du -sh "$s" | cut -f1))"; done
    rsync "${opts[@]}" --rsync-path="mkdir -p '${REMOTE_EXPORT_ROOT}' && rsync" "${exports[@]}" "${remote}:${REMOTE_EXPORT_ROOT}/"
fi

for s in "${datasets[@]}"; do
    case "$s/" in "${DATA_ROOT}/"*) ;; *) echo "Dataset must be under \$DATA_ROOT: $s" >&2; exit 1 ;; esac
    rel=${s#"${DATA_ROOT}/"}
    stage="${DATA_ROOT}/upload_staging/${rel}"
    list="${DATA_ROOT}/upload_staging/${rel//\//__}.files"
    rm -rf "$stage"; mkdir -p "$stage"
    echo "== dataset ${rel}"
    $PY prepare_dataset_upload.py --dataset "$s" --data_root "$DATA_ROOT" --remote_root "$REMOTE_DATA_ROOT" \
        --staging "$stage" --file_list "$list"
    echo "-- audio -> ${remote}:${REMOTE_DATA_ROOT}/ (same relative paths)"
    rsync "${opts[@]}" --files-from="$list" --rsync-path="mkdir -p '${REMOTE_DATA_ROOT}' && rsync" \
        "${DATA_ROOT}/" "${remote}:${REMOTE_DATA_ROOT}/"
    echo "-- jsons (paths rewritten) -> ${remote}:${REMOTE_DATA_ROOT}/${rel}/"
    rsync "${opts[@]}" --rsync-path="mkdir -p '${REMOTE_DATA_ROOT}/${rel}' && rsync" \
        "${stage}/" "${remote}:${REMOTE_DATA_ROOT}/${rel}/"
done

ssh -o ControlPath="${CM}" -O exit "$remote" 2>/dev/null || true
echo
echo "Done. On the cluster:"
for s in "${exports[@]}"; do echo "  SUBSET_DIR=${REMOTE_EXPORT_ROOT}/$(basename "$s") ./run_qwen3_uq_benchmark.sh"; done
for s in "${datasets[@]}"; do echo "  SUBSET_DIR=${REMOTE_DATA_ROOT}/${s#"${DATA_ROOT}/"} ./run_qwen3_uq_benchmark.sh"; done
