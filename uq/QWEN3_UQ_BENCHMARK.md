# Qwen3-Omni UQ benchmark on the cluster (nano5)

Runs `qwen3_uq_benchmark.py` in full precision (bf16, vLLM) on an exported stage-2 item set. The kept
experiment is the unfiltered random 1k subset `audiomcq50k_gated_random1k_s0` with all three tool
contexts; design and local results: `../experiment_logs/2026-12-23_qwen3_tool_context_uq.md` (§10).
Agents do not submit jobs: hand the sbatch commands to the user (repo-root `CLAUDE.md`). No audio
tools run on the cluster; the tool outputs are already in the exported set.

## Inputs

Paths are defined in `../cluster_paths.sh`. The set is made on the PC by `export_random_subset.py`
and uploaded by the user with `push_exports_to_nano5.sh`:

```
$REMOTE_EXPORT_ROOT/audiomcq50k_gated_random1k_s0/
  original_subset.json, tool_applied_subset.json   same ids, same order
  manifest.json      per id: tool_chain[{tool, parameters}] (required by before_after / agent)
  filter.json        how the set was drawn; its export_dir is used to re-root the PC audio paths
  original/, tool_applied/                         audio
  reference/         the PC's IQ2_M results on the same items
```

## Run (from `uq/`; logs in `uq/logs/`)

```bash
SMOKE=1 sbatch --time=00:30:00 qwen3_bf16_contexts.sbatch   # 16 items per context, own output dir
sbatch qwen3_bf16_contexts.sbatch                           # all 1k; resubmit to resume
```

Environment `verl-omni` (vLLM `0.27.0+cu129`), one H100, `bfloat16`.

## Check the smoke run

- `prediction` is a real answer (e.g. `"B. Dog barking"`), not empty or garbled; garbage means the audio
  placeholder/prompt does not match the model.
- `uncertainty` has non-null entropies and `p_true` between 0 and 1. All-null entropies: vLLM's logprob
  output shape changed (`_sequence_logprob` in `uncertainty_quantification_tools/uncertainty.py`);
  all-null `p_true`: no True/False in the first token's top-20, see `p_true_raw_response`.
- `before_after` and `agent` send two audios per prompt; this path could not be tested on the PC.

## Results

`$REMOTE_QWEN3_OUTPUT_ROOT/audiomcq50k_gated_random1k_s0_bf16_ctx/`: per-side result files and one
summary per context. The job ends with `compare_quant_uq.py` (bf16 reference vs IQ2_M) per context.
Re-summarise without a GPU: `python qwen3_uq_benchmark.py --subset_dir ... --output_dir ... --context <ctx> --summary_only`.
Then update the experiment log.

## Known issues

- GPU nodes have no nvcc, so FlashInfer's JIT sampler fails at engine start (job 427150); the sbatch sets
  `VLLM_USE_FLASHINFER_SAMPLER=0` (same distribution).
- `pthread_create failed: Resource temporarily unavailable`: cap threads (`OMP/MKL/RAYON_NUM_THREADS=2`), already set.
- OOM in engine start-up profiling: lower `GPU_MEM_UTIL` before changing anything else.

Keep fixed for comparability: the prompts in `tool_context.py`, greedy answers, 10 samples at T=1.0, and
"correct = answer text contained in the prediction".
