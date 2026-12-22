#!/bin/bash
#SBATCH --job-name=qwen3_bf16_ctx
#SBATCH --partition=normal
#SBATCH --account=MST113234
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH -o ./logs/qwen3_bf16_ctx_%j.log
#SBATCH -e ./logs/qwen3_bf16_ctx_%j.err

# Full-precision (bf16, vLLM) Qwen3-Omni on the three tool contexts of the PC's quantized run
# (run_qwen3_llamacpp_local.sh CONTEXT=all, llama.cpp IQ2_M; experiment log:
# experiment_logs/2026-12-23_qwen3_tool_context_uq.md), on the same 1k items:
#   1. tool_only     only the tool-applied audio
#   2. before_after  original + tool-applied audio, "After applying the tool `x` ..., the audio is: <a>"
#   3. agent         both audios inside the project's tool-calling agent transcript
# The original side (original audio only) is computed once and shared. Prompts: tool_context.py.
#
# Input: export from the PC (uq/export_random_subset.py, unfiltered random 1k of the 50k gated set,
# seed 0, with the IQ2_M results of all three contexts in reference/), uploaded with
# uq/push_exports_to_nano5.sh. Submit from uq/:
#   SMOKE=1 sbatch --time=00:30:00 qwen3_bf16_contexts.sbatch   # first: 16 items per context, own output dir
#   sbatch qwen3_bf16_contexts.sbatch                            # then all 1k (resumable; rerun to continue)
# Overrides: SET, OUT_NAME, MODEL, SAMPLES (default 10: adds the entropies; greedy answer and
# P(True) don't depend on it), CONTEXTS (default "tool_only before_after agent"), BATCH_SIZE.
#
# One H100: bf16 weights ~62 GiB + KV cache at 0.92 utilisation (see qwen3_bf16_uq.sbatch).
# max_model_len: tool_only/before_after prompts are <= ~1.3k tokens; agent prompts ~4.0k (the
# 14-tool catalogue alone is ~3.2k), so agent gets 6144 (prompt + 256 generated tokens).
# At the end, compare_quant_uq.py compares bf16 (reference) with IQ2_M (candidate) per context.

ml load miniconda3/24.11.1
source $(conda info --base)/etc/profile.d/conda.sh
conda activate verl-omni
unset ROCR_VISIBLE_DEVICES                 # Slurm exports it; some GPU stacks reject it
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0       # no nvcc on the GPU nodes for FlashInfer's JIT sampler (job 427150)
mkdir -p logs
source ../cluster_paths.sh
echo "Start: $(date)  Node: $(hostname)  git: $(git -C .. rev-parse --short HEAD 2>/dev/null) $(git -C .. status --porcelain 2>/dev/null | wc -l) uncommitted"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

SET=${SET:-audiomcq50k_gated_random1k_s0}
SUBSET_DIR=${REMOTE_EXPORT_ROOT}/${SET}
[ -f "${SUBSET_DIR}/original_subset.json" ] && [ -f "${SUBSET_DIR}/manifest.json" ] || {
    echo "No export (with manifest.json) at ${SUBSET_DIR}: run export_random_subset.py + push_exports_to_nano5.sh on the PC first" >&2
    exit 1; }
MODEL=${MODEL:-/work/u1501463/Qwen3-Omni-30B-A3B-Instruct}
SAMPLES=${SAMPLES:-10}
BATCH_SIZE=${BATCH_SIZE:-32}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-128}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.92}
CONTEXTS=${CONTEXTS:-tool_only before_after agent}
EXTRA=()
if [ "${SMOKE:-0}" = 1 ]; then
    OUT_NAME=${OUT_NAME:-${SET}_bf16_ctx_smoke}
    EXTRA+=(--limit 16)
else
    OUT_NAME=${OUT_NAME:-${SET}_bf16_ctx}
fi
OUTPUT_DIR=${REMOTE_QWEN3_OUTPUT_ROOT}/${OUT_NAME}
echo "SET=${SET}  OUTPUT=${OUTPUT_DIR}  contexts=${CONTEXTS}  samples=${SAMPLES}  batch=${BATCH_SIZE}"

FAILED=()
for CTX in ${CONTEXTS}; do
    [ "${CTX}" = agent ] && MAX_LEN=6144 || MAX_LEN=4096
    echo "===== $(date) context ${CTX} (max_model_len ${MAX_LEN}) ====="
    python qwen3_uq_benchmark.py --backend vllm --context "${CTX}" \
        --subset_dir "${SUBSET_DIR}" --output_dir "${OUTPUT_DIR}" \
        --model "${MODEL}" --tensor_parallel_size 1 --dtype bfloat16 \
        --gpu_memory_utilization "${GPU_MEM_UTIL}" --max_model_len "${MAX_LEN}" --max_num_seqs "${MAX_NUM_SEQS}" \
        --no_image_video --download_dir "${REMOTE_HF_CACHE}" \
        --batch_size "${BATCH_SIZE}" \
        --uq_num_samples "${SAMPLES}" --uq_sample_temperature 1.0 --uq_p_true --no-uq_semantic_entropy \
        "${EXTRA[@]}" || FAILED+=("${CTX}")
done

# bf16 vs the PC's IQ2_M run on the same items, per context (CPU only).
if [ -d "${SUBSET_DIR}/reference" ]; then
    for CTX in ${CONTEXTS}; do
        [ "${CTX}" = tool_only ] && SIDE=tool_applied || SIDE=tool_applied_${CTX}
        echo "===== bf16 (reference) vs IQ2_M (candidate): ${CTX} ====="
        python compare_quant_uq.py --tool-side "${SIDE}" "${OUTPUT_DIR}" "${SUBSET_DIR}/reference" \
            || echo "comparison failed for ${CTX} (results are fine; rerun compare_quant_uq.py by hand)" >&2
    done
fi
echo "End: $(date)  failed contexts: ${FAILED[*]:-none}"
[ ${#FAILED[@]} -eq 0 ]
