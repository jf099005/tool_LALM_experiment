"""Qwen3-Omni UQ benchmark on an (original, tool-applied) item set: does the tool help?

Runs Qwen3-Omni on the same items twice -- without the tool (original audio) and with it
(tool-applied audio) -- in lockstep, computing UQ metrics
(predictive / length-normalized / discrete-semantic entropy over K samples, P(True)), then
summarises accuracy, accuracy gain, the T->T/T->F/F->T/F->F confusion, and the per-side means
and mean change of every UQ metric, overall and per applied tool.

Input: a dataset dir in gen_2nd_2_data/build_dataset.py's layout, typically one exported by
`export_random_subset.py` (original_subset.json, tool_applied_subset.json,
and optionally manifest.json for the per-tool breakdown and filter.json, whose recorded
`export_dir` lets the audio paths be re-rooted when the dir was copied to another machine).

Output (in --output_dir):
    <tag>_original_uq_results_no_tool_chain_results.json
    <tag>_tool_applied_uq_results_no_tool_chain_results.json
    <tag>_summary.json
where <tag> = --tag (default: the model dir/name's basename). Progress is appended after
every batch (`.partial.jsonl`), so the run can be interrupted and resumed (--no-cont restarts).

--context sets what the model sees on the tool side (tool_context.py):
    tool_only     only the tool-applied audio (default; the files above)
    before_after  original + tool-applied audio, "After applying the tool `x` (...) ..., the audio is: <a>"
    agent         both audios inside the project's tool-calling agent transcript (# Tools system
                  turn, <tool_call>, `Output of step 1: <audio_1>` tool turn)
The original side is the same in every context, so its results file is shared (computed once per
output dir); the tool side of before_after/agent goes to
    <tag>_tool_applied_<context>_uq_results_no_tool_chain_results.json, <tag>_<context>_summary.json
before_after/agent need manifest.json (the applied tool and its parameters).

Usage (local quantised model: run_qwen3_llamacpp_local.sh; cluster: qwen3_bf16_contexts.sbatch):
    python qwen3_uq_benchmark.py --subset_dir exports/audiomcq50k_gated_random1k_s0 --output_dir predictions/qwen3_uq
    python qwen3_uq_benchmark.py --subset_dir ... --output_dir ... --context before_after
    python qwen3_uq_benchmark.py --subset_dir ... --output_dir ... --summary_only   # re-summarise, no model
"""
from __future__ import annotations

import collections
import dataclasses
import json
import math
import os
from argparse import ArgumentParser, BooleanOptionalAction
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

os.environ.pop("TRITON_PTXAS_PATH", None)

from tqdm import tqdm

from result_io import (
    append_partial,
    load_audio,
    load_previous_results,
    load_subset,
    partial_path,
    save_results_atomic,
)
from uncertainty_quantification_tools import AUDIO_TOKEN, QWEN3_OMNI_AUDIO_TOKEN, compute_uncertainty_batch
import tool_context
from tool_context import CONTEXTS
from uncertainty_quantification_tools import (
    build_self_verification_prompt,
    discrete_semantic_entropy,
    length_normalized_entropy,
    p_true_from_first_token_logprobs,
    predictive_entropy,
)

SIDES = ("original", "tool_applied")
METRICS = ["p_true", "predictive_entropy", "length_normalized_entropy", "discrete_semantic_entropy", "semantic_entropy"]
RESULT_SUFFIX = "_uq_results_no_tool_chain_results.json"
DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


def parse_arguments():
    p = ArgumentParser(description="Qwen3-Omni UQ benchmark: original vs tool-applied audio of the same items.")
    p.add_argument("--subset_dir", type=Path, help="dir with original_subset.json + tool_applied_subset.json "
                                                   "(e.g. from export_random_subset.py)")
    p.add_argument("--original_subset", type=Path, help="override: original subset json")
    p.add_argument("--tool_applied_subset", type=Path, help="override: tool-applied subset json")
    p.add_argument("--output_dir", type=Path, default=None,
                   help="default: $REMOTE_QWEN3_OUTPUT_ROOT/<subset_dir name> (cluster_paths.sh)")
    p.add_argument("--tag", default=None, help="result-file prefix (default: model basename)")
    p.add_argument("--context", choices=CONTEXTS, default="tool_only",
                   help="tool side: tool_only = tool-applied audio only; before_after = original + "
                        "tool-applied audio with the tool named; agent = both inside the agent's tool-call "
                        "transcript (see tool_context.py)")
    p.add_argument("--path_remap", nargs=2, action="append", metavar=("OLD_PREFIX", "NEW_PREFIX"), default=[],
                   help="rewrite audio-path prefixes (repeatable); filter.json's export_dir is remapped automatically")
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N items of each subset (smoke test; use a separate --output_dir)")
    p.add_argument("--summary_only", action="store_true", help="only (re)compute the summary from existing results")
    p.add_argument("--cont", "--resume", dest="cont", action=BooleanOptionalAction, default=True,
                   help="resume from existing results (default on; --no-cont starts over)")

    # Backend: vLLM in-process (default; the cluster run), or a running llama.cpp server
    # (llama-server with a Qwen3-Omni GGUF + mmproj; for a small GPU, see run_qwen3_llamacpp_local.sh).
    p.add_argument("--sides", nargs="+", choices=list(SIDES), default=list(SIDES),
                   help="llamacpp backend only: score just these sides (the paired summary needs both)")
    p.add_argument("--backend", choices=["vllm", "llamacpp"], default="vllm")
    p.add_argument("--server_url", default="http://127.0.0.1:8080", help="llamacpp backend: llama-server URL")
    p.add_argument("--concurrency", type=int, default=4,
                   help="llamacpp backend: items in flight at once (match llama-server --parallel)")

    # Model / vLLM .
    p.add_argument("--model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    p.add_argument("--tensor_parallel_size", type=int, default=2)
    p.add_argument("--dtype", default="float16", help="float16 for V100 (no bf16); bfloat16 on newer GPUs")
    p.add_argument("--max_model_len", type=int, default=20000)
    p.add_argument("--max_num_seqs", type=int, default=32)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--mm_processor_cache_gb", type=float, default=0,
                   help="vLLM multimodal preprocessor cache; 0 = off (each clip is seen once, the cache only costs RAM)")
    p.add_argument("--enforce_eager", action="store_true")
    # Small-GPU options (off by default; the cluster run needs none of them).
    p.add_argument("--cpu_offload_gb", type=float, default=0,
                   help="keep this many GB of weights in CPU RAM (streamed over PCIe every step; slow)")
    p.add_argument("--max_num_batched_tokens", type=int, default=None)
    p.add_argument("--extra_engine_args", type=json.loads, default={},
                   help='extra vllm.LLM kwargs as JSON, e.g. \'{"offload_group_size": 3, "offload_num_in_group": 2}\' '
                        "(vLLM >= 0.2x prefetch offloading)")
    p.add_argument("--no_image_video", action="store_true",
                   help="limit image/video to 0 per prompt so vLLM doesn't reserve memory for them")
    p.add_argument("--download_dir", default=os.environ.get("REMOTE_HF_CACHE") or os.environ.get("HF_HUB_CACHE")
                   or "/work/u1501463/hf_cache", help="model download cache (default: cluster_paths.sh's REMOTE_HF_CACHE)")
    p.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16, help="items per llm.generate call; progress saved per batch")

    # UQ.
    p.add_argument("--uq_num_samples", type=int, default=10)
    p.add_argument("--uq_sample_temperature", type=float, default=1.0)
    p.add_argument("--uq_semantic_entropy", action=BooleanOptionalAction, default=False)
    p.add_argument("--uq_p_true", action=BooleanOptionalAction, default=True)
    p.add_argument("--audio_token", default=None,
                   help="vLLM backend: the model's audio placeholder. Default: Qwen2.5-Omni's "
                        "<|audio_bos|><|AUDIO|><|audio_eos|> if the model name contains 'Qwen2.5', else Qwen3-Omni's")
    p.add_argument("--dedupe_original", action=BooleanOptionalAction, default=True,
                   help="items sharing a manifest base_id (one question, several tool copies) score the "
                        "original side once and share that result")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def subset_paths(args):
    o = args.original_subset or (args.subset_dir / "original_subset.json" if args.subset_dir else None)
    t = args.tool_applied_subset or (args.subset_dir / "tool_applied_subset.json" if args.subset_dir else None)
    if o is None or t is None:
        raise SystemExit("Pass --subset_dir, or both --original_subset and --tool_applied_subset.")
    return Path(o), Path(t)


def path_remaps(args) -> List[tuple]:
    remaps = [tuple(r) for r in args.path_remap]
    if args.subset_dir and (args.subset_dir / "filter.json").exists():
        exported_at = json.loads((args.subset_dir / "filter.json").read_text(encoding="utf-8")).get("export_dir")
        here = str(args.subset_dir.expanduser().resolve())
        if exported_at and exported_at != here:
            remaps.append((exported_at, here))
    return remaps


def remap(path: str, remaps) -> str:
    for old, new in remaps:
        if path.startswith(old):
            return new + path[len(old):]
    return path


def load_chains(args) -> Dict[str, List[dict]]:
    """id -> tool_chain [{tool, parameters, ...}] from manifest.json ({} without one)."""
    manifest = args.subset_dir / "manifest.json" if args.subset_dir else None
    if not manifest or not manifest.exists():
        return {}
    return {r["id"]: r.get("tool_chain") or [] for r in json.loads(manifest.read_text(encoding="utf-8"))}


def load_tools(args) -> Dict[str, str]:
    return {i: "+".join(s["tool"] for s in chain) or "(none)" for i, chain in load_chains(args).items()}


def original_representatives(args, subsets) -> Dict[str, str]:
    """id -> id whose original-side result it shares: the first item with the same manifest
    `base_id` (several tool copies of one question have the same original audio and prompt)."""
    manifest = args.subset_dir / "manifest.json" if args.subset_dir else None
    ids = [i["id"] for i in subsets["original"]]
    if not args.dedupe_original or not manifest or not manifest.exists():
        return {i: i for i in ids}
    base = {r["id"]: r.get("base_id") or r["id"] for r in json.loads(manifest.read_text(encoding="utf-8"))}
    first = {}
    for i in ids:
        first.setdefault(base.get(i, i), i)
    return {i: first[base.get(i, i)] for i in ids}


def pending_tasks(args, subsets, done, sides=SIDES):
    """Lockstep: item i on both sides before item i+1, so the two always cover the same items.
    The original side only runs for each question's representative (see original_representatives)."""
    rep = args.original_rep
    return [(side, idx, subsets[side][idx - 1])
            for idx in range(1, max(len(s) for s in subsets.values()) + 1)
            for side in SIDES
            if side in sides and idx <= len(subsets[side])
            and subsets[side][idx - 1]["id"] not in done[side]
            and not (side == "original" and rep[subsets[side][idx - 1]["id"]] != subsets[side][idx - 1]["id"])]


def finalize_results(args, subsets, out_paths, sides=SIDES) -> None:
    """Merge each side's progress log into its final results file (subset order); copies of one
    question get the representative's original-side entry under their own id."""
    for side in sides:
        results = {r["id"]: r for r in load_previous_results(str(out_paths[side]))}
        if side == "original":
            for i, r in args.original_rep.items():
                if i not in results and r in results:
                    results[i] = {**results[r], "id": i, "shared_from": r}
        save_results_atomic([results[i["id"]] for i in subsets[side] if i["id"] in results], str(out_paths[side]))
        if os.path.exists(partial_path(str(out_paths[side]))):
            os.remove(partial_path(str(out_paths[side])))


def result_label(side: str, context: str) -> str:
    """Result-file label: the original side (always tool_only) is shared by every context."""
    return side if side == "original" or context == "tool_only" else f"{side}_{context}"


def summary_name(tag: str, context: str) -> str:
    return f"{tag}_summary.json" if context == "tool_only" else f"{tag}_{context}_summary.json"


AGENT_SYSTEM_STUB = "<|im_start|>system\n[agent system turn: tool_context.agent_system_prompt]<|im_end|>\n"


def stored_prompt(prompt: str) -> str:
    """Prompt as saved in the results: the agent context's ~12k-char system turn (the same tool
    catalogue for every item) is replaced by a stub, or 50k entries would take ~600 MB."""
    if "\n# Tools\n" in prompt.split("<|im_end|>", 1)[0]:
        return AGENT_SYSTEM_STUB + prompt.split("<|im_end|>\n", 1)[1]
    return prompt


def item_prompt(args, task, remaps, audio_token: str):
    """(prompt, audio paths in prompt order, verify) for one task; see tool_context.build."""
    side, idx, item = task
    path = lambda it: remap(it.get("audio_path") or it.get("audio_url"), remaps)
    original = args.subsets["original"][idx - 1]
    return tool_context.build(
        args.context, side, item, path(item), path(original), args.chains.get(item["id"]),
        system_prompt=args.system_prompt, tool_names=args.tool_names, audio_token=audio_token)


def load_reference(args) -> Dict[str, dict]:
    """Per-item values from the run the set was filtered on (filter.json), for comparison."""
    f = args.subset_dir / "filter.json" if args.subset_dir else None
    if not f or not f.exists():
        return {}
    return {it["id"]: it for it in json.loads(f.read_text(encoding="utf-8")).get("items", [])}


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def build_llm(args):
    from vllm import LLM
    from vllm.engine.arg_utils import EngineArgs

    n_audio = 1 if args.context == "tool_only" else 2
    kwargs = dict(
        model=args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"audio": n_audio, "image": 0, "video": 0} if args.no_image_video else {"audio": n_audio},
        trust_remote_code=True,
        download_dir=args.download_dir,
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        enforce_eager=args.enforce_eager,
    )
    if "qwen2.5-omni" in args.model.lower():
        # vLLM 0.10.1 sizes Qwen2.5-Omni's encoder cache from image/video tokens only (audio is
        # missing): with both at 0 the cache is never created and audio requests hang forever,
        # while a full-size dummy image OOMs a 12 GB card. So: one tiny image, no video.
        kwargs["limit_mm_per_prompt"] = {"audio": n_audio, "image": 1, "video": 0}
        kwargs["mm_processor_kwargs"] = {"max_pixels": 64 * 28 * 28}
    if args.cpu_offload_gb:
        kwargs["cpu_offload_gb"] = args.cpu_offload_gb
    if args.max_num_batched_tokens:
        kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    kwargs.update(args.extra_engine_args)
    # Only on vLLM versions that have it (the cluster's may differ from the local one).
    if "mm_processor_cache_gb" in {f.name for f in dataclasses.fields(EngineArgs)}:
        kwargs["mm_processor_cache_gb"] = args.mm_processor_cache_gb
    return LLM(**kwargs)


def drop_old_results(args, out_paths: Dict[str, Path]) -> None:
    """--no-cont: delete old results first; otherwise the final merge, which prefers the results
    file over the progress log for the same id, would keep the old entries. The original side is
    shared by every context, so only a tool_only run restarts it."""
    if args.cont:
        return
    for side in SIDES:
        if side == "original" and args.context != "tool_only":
            continue
        for p in (str(out_paths[side]), partial_path(str(out_paths[side]))):
            if os.path.exists(p):
                os.remove(p)


def run(args, llm, subsets: Dict[str, List[dict]], out_paths: Dict[str, Path], remaps) -> None:
    from vllm import SamplingParams

    greedy = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    drop_old_results(args, out_paths)
    done = {}
    for side in SIDES:
        prev = load_previous_results(str(out_paths[side])) if args.cont else []
        done[side] = {r["id"] for r in prev}
        if prev:
            print(f"Resuming {side}: {len(prev)} item(s) done")

    tasks = pending_tasks(args, subsets, done)
    batches = [tasks[i:i + args.batch_size] for i in range(0, len(tasks), args.batch_size)]
    total = len(tasks) + sum(len(d) for d in done.values())

    def prepare(task):
        side, idx, item = task
        prompt, audio_paths, verify = item_prompt(args, task, remaps, args.audio_token)
        return {
            "side": side, "idx": idx, "id": item["id"],
            "question": item.get("question", ""), "choices": item.get("choice", []),
            "answer": item.get("answer", "N/A"),
            "prompt": prompt, "verify": verify,
            "multi_modal_data": {"audio": [load_audio(p) for p in audio_paths]},
        }

    needs_samples = args.uq_num_samples > 0
    with ThreadPoolExecutor(max_workers=4) as pool, tqdm(total=total, initial=total - len(tasks)) as bar:
        future = pool.map(prepare, batches[0]) if batches else None
        for bi in range(len(batches)):
            batch = list(future)
            future = pool.map(prepare, batches[bi + 1]) if bi + 1 < len(batches) else None
            outputs = llm.generate([{"prompt": b["prompt"], "multi_modal_data": b["multi_modal_data"]} for b in batch],
                                   sampling_params=greedy, use_tqdm=False)
            for b, out in zip(batch, outputs):
                b["greedy_prediction"] = out.outputs[0].text.strip()
                if b["verify"] is not None:  # P(True) in the same context (else the default prompt)
                    b["verification_prompt"] = b["verify"](b["greedy_prediction"])
            uq = compute_uncertainty_batch(
                llm, batch, system_prompt=args.system_prompt,
                num_samples=args.uq_num_samples if needs_samples else 0,
                sample_temperature=args.uq_sample_temperature, max_tokens=args.max_tokens,
                compute_semantic=args.uq_semantic_entropy, compute_p_true=args.uq_p_true,
                audio_token=args.audio_token,
            )
            for side in SIDES:
                entries = [{
                    "index": b["idx"],
                    "prompt": stored_prompt(b["prompt"]),
                    "load tool chain results": False,
                    "id": b["id"],
                    "question": b["question"],
                    "choices": b["choices"],
                    "answer": b["answer"],
                    "prediction": b["greedy_prediction"],
                    "correct": b["answer"] != "N/A" and b["answer"].strip() in b["greedy_prediction"],
                    "uncertainty": u,
                } for b, u in zip(batch, uq) if b["side"] == side]
                if entries:
                    append_partial(entries, str(out_paths[side]))
            bar.update(len(batch))

    finalize_results(args, subsets, out_paths)


# ---------------------------------------------------------------------------
# llama.cpp backend
# ---------------------------------------------------------------------------

# llama-server's media placeholder: random per server start (LLAMA_MEDIA_MARKER pins it), published
# as /props "media_marker"; mtmd adds <|audio_start|>/<|audio_end|> around it itself.
LLAMACPP_DEFAULT_MEDIA_MARKER = "<__media__>"


def llamacpp_media_marker(server_url: str) -> str:
    import urllib.request

    try:
        with urllib.request.urlopen(server_url.rstrip("/") + "/props", timeout=30) as resp:
            props = json.loads(resp.read().decode("utf-8"))
    except OSError as exc:
        raise SystemExit(f"llama-server not reachable at {server_url}: {exc}")
    if not (props.get("modalities") or {}).get("audio", False):
        raise SystemExit("llama-server has no audio support loaded (start it with the Qwen3-Omni --mmproj)")
    return props.get("media_marker") or LLAMACPP_DEFAULT_MEDIA_MARKER, int(props.get("total_slots") or 1)

# Neutral sampling, matching vLLM's defaults (llama.cpp otherwise applies top-k 40, top-p 0.95,
# min-p 0.05 ...), so the sampled distribution is the model's own -- the UQ metrics depend on it.
_NEUTRAL_SAMPLING = {
    "top_k": 0, "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0, "repeat_penalty": 1.0,
    "presence_penalty": 0.0, "frequency_penalty": 0.0, "dry_multiplier": 0.0, "xtc_probability": 0.0,
    "top_n_sigma": -1.0, "mirostat": 0,
}


def _post(url: str, payload: dict, timeout: float = 3600.0):
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # surface llama-server's own message
        raise RuntimeError(f"llama-server {exc.code}: {exc.read().decode('utf-8', 'replace')[:500]}") from exc


def _completions(result) -> List[dict]:
    """/completion returns one object, or a list of them for n_cmpl > 1."""
    if isinstance(result, list):
        return result
    return result.get("results", [result]) if isinstance(result, dict) else []


def _token_logprobs(completion: dict) -> List[float]:
    probs = completion.get("completion_probabilities") or completion.get("probs") or []
    return [p["logprob"] for p in probs if p.get("logprob") is not None]


def llamacpp_item(args, task, remaps) -> dict:
    """Greedy answer + K samples + P(True) for one item via llama-server; same result entry
    (and `uncertainty` dict) as the vLLM path."""
    import base64

    side, idx, item = task
    question, choices, answer = item.get("question", ""), item.get("choice", []), item.get("answer", "N/A")
    prompt, audio_paths, verify = item_prompt(args, task, remaps, QWEN3_OMNI_AUDIO_TOKEN)
    audio_b64 = [base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in audio_paths]
    server_prompt = prompt.replace(QWEN3_OMNI_AUDIO_TOKEN, args.media_marker)
    url = args.server_url.rstrip("/") + "/completion"

    def ask(text, **params):
        payload = {"prompt": {"prompt_string": text, "multimodal_data": audio_b64},
                   "cache_prompt": True, **_NEUTRAL_SAMPLING, **params}
        return _completions(_post(url, payload))

    greedy = ask(server_prompt, temperature=0.0, n_predict=args.max_tokens)[0]
    prediction = greedy["content"].strip()

    uq: Dict = {"num_samples": args.uq_num_samples}
    if args.uq_num_samples > 0:
        samples, k = [], 0
        while k < args.uq_num_samples:  # n_cmpl <= server slots per request; distinct seed per chunk
            n = min(args.server_slots, args.uq_num_samples - k)
            samples += ask(server_prompt, temperature=args.uq_sample_temperature, n_predict=args.max_tokens,
                           n_cmpl=n, n_probs=1, seed=idx * 1000 + k)
            k += n
        texts = [c["content"].strip() for c in samples]
        logprob_sums, lengths = [], []
        for c in samples:
            lps = _token_logprobs(c)
            logprob_sums.append(sum(lps) if lps else None)
            lengths.append(len(lps))
        uq["sampled_predictions"] = texts
        uq["predictive_entropy"] = predictive_entropy(logprob_sums)
        uq["length_normalized_entropy"] = length_normalized_entropy(logprob_sums, lengths)
        uq["discrete_semantic_entropy"], uq["answer_distribution"] = discrete_semantic_entropy(texts, choices)
    if args.uq_p_true:
        if verify is not None:  # P(True) in the same context
            verify_prompt = verify(prediction).replace(QWEN3_OMNI_AUDIO_TOKEN, args.media_marker)
        else:
            verify_prompt = build_self_verification_prompt(
                system_prompt=args.system_prompt, question=question, choices=choices,
                candidate_answer=prediction, num_audio_tokens=1, audio_token=args.media_marker,
            )
        out = ask(verify_prompt, temperature=0.0, n_predict=5, n_probs=20)[0]
        probs = out.get("completion_probabilities") or out.get("probs") or []
        first = {t["token"]: t["logprob"] for t in probs[0].get("top_logprobs", [])} if probs else None
        uq["p_true"] = p_true_from_first_token_logprobs(first)
        uq["p_true_raw_response"] = out["content"].strip()

    return {
        "side": side,
        "entry": {
            "index": idx, "prompt": stored_prompt(prompt), "load tool chain results": False, "id": item["id"],
            "question": question, "choices": choices, "answer": answer, "prediction": prediction,
            "correct": answer != "N/A" and answer.strip() in prediction, "uncertainty": uq,
        },
    }


def run_llamacpp(args, subsets: Dict[str, List[dict]], out_paths: Dict[str, Path], remaps) -> None:
    """Same lockstep order, progress files and resume behaviour as run(), via llama-server."""
    # n_cmpl per request can't exceed the server's slot count, so samples go out in chunks.
    args.media_marker, args.server_slots = llamacpp_media_marker(args.server_url)
    drop_old_results(args, out_paths)
    done = {}
    for side in SIDES:
        prev = load_previous_results(str(out_paths[side])) if args.cont else []
        done[side] = {r["id"] for r in prev}
        if prev:
            print(f"Resuming {side}: {len(prev)} item(s) done")
    tasks = pending_tasks(args, subsets, done, args.sides)
    total = len(tasks) + sum(len(done[s]) for s in args.sides)
    chunk = max(args.batch_size, args.concurrency)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, tqdm(total=total, initial=total - len(tasks)) as bar:
        for start in range(0, len(tasks), chunk):
            results = list(pool.map(lambda t: llamacpp_item(args, t, remaps), tasks[start:start + chunk]))
            for side in SIDES:
                entries = [r["entry"] for r in results if r["side"] == side]
                if entries:
                    append_partial(entries, str(out_paths[side]))
            bar.update(len(results))
    finalize_results(args, subsets, out_paths, args.sides)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _mean(values) -> Optional[float]:
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(values) / len(values) if values else None


def summarize_group(pairs) -> dict:
    """pairs: list of (original_entry, tool_applied_entry)."""
    n = len(pairs)
    conf = collections.Counter(("T" if o["correct"] else "F") + "->" + ("T" if t["correct"] else "F") for o, t in pairs)
    acc_o = sum(o["correct"] for o, _ in pairs) / n if n else None
    acc_t = sum(t["correct"] for _, t in pairs) / n if n else None
    metrics = {}
    for m in METRICS:
        vo = [(o.get("uncertainty") or {}).get(m) for o, _ in pairs]
        vt = [(t.get("uncertainty") or {}).get(m) for _, t in pairs]
        if all(v is None for v in vo + vt):
            continue
        metrics[m] = {
            "mean_original": _mean(vo),
            "mean_tool_applied": _mean(vt),
            "mean_delta": _mean([b - a for a, b in zip(vo, vt) if a is not None and b is not None]),
        }
    return {
        "n": n,
        "accuracy_original": acc_o,
        "accuracy_tool_applied": acc_t,
        "accuracy_gain": (acc_t - acc_o) if n else None,
        "confusion": {k: conf[k] for k in ("T->T", "T->F", "F->T", "F->F")},
        "net_correct_gain": conf["F->T"] - conf["T->F"],
        "uq": metrics,
    }


def summarize(args, out_paths: Dict[str, Path], tag: str) -> dict:
    res = {side: {r["id"]: r for r in load_previous_results(str(out_paths[side]))} for side in SIDES}
    ids = [i for i in res["original"] if i in res["tool_applied"]]
    pairs = {i: (res["original"][i], res["tool_applied"][i]) for i in ids}
    tools = load_tools(args)
    ref = load_reference(args)

    summary = {"model": args.model, "tag": tag, "context": args.context,
               "subset_dir": str(args.subset_dir) if args.subset_dir else None,
               "overall": summarize_group(list(pairs.values()))}
    # agent context: the model may call another tool instead of answering (counted as wrong).
    extra_calls = sum("<tool_call>" in t["prediction"] for _, t in pairs.values())
    if args.context == "agent":
        summary["tool_side_extra_tool_calls"] = extra_calls
    if tools:
        by_tool = collections.defaultdict(list)
        for i, pair in pairs.items():
            by_tool[tools.get(i, "(unknown)")].append(pair)
        summary["per_tool"] = {t: summarize_group(p) for t, p in sorted(by_tool.items(), key=lambda kv: -len(kv[1]))}
    if ref:
        common = [i for i in ids if i in ref]
        if common:
            summary["reference_run"] = {  # the model the set was filtered on, same items
                "n": len(common),
                "accuracy_original": sum(ref[i]["correct_original"] for i in common) / len(common),
                "accuracy_tool_applied": sum(ref[i]["correct_tool_applied"] for i in common) / len(common),
            }

    out = args.output_dir / summary_name(tag, args.context)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    o = summary["overall"]
    pct = lambda v: "n/a" if v is None else f"{v:.2%}"
    print(f"\n=== {tag} [{args.context}]: original (no tool) vs tool side, {o['n']} paired item(s) ===")
    print(f"accuracy        : {pct(o['accuracy_original'])} -> {pct(o['accuracy_tool_applied'])}"
          f"   gain {o['accuracy_gain']:+.2%}" if o["n"] else "no paired results yet")
    if o["n"]:
        c = o["confusion"]
        print(f"confusion       : T->T {c['T->T']}  T->F {c['T->F']}  F->T {c['F->T']}  F->F {c['F->F']}"
              f"   net {o['net_correct_gain']:+d}")
        for m, v in o["uq"].items():
            fmt = lambda x: "n/a" if x is None else f"{x:.4f}"
            print(f"{m:26}: {fmt(v['mean_original'])} -> {fmt(v['mean_tool_applied'])}   mean Δ {fmt(v['mean_delta'])}")
    if args.context == "agent":
        print(f"tool side answered with another <tool_call>: {extra_calls}")
    if "reference_run" in summary:
        r = summary["reference_run"]
        print(f"reference run   : {pct(r['accuracy_original'])} -> {pct(r['accuracy_tool_applied'])} on the same {r['n']} items")
    if "per_tool" in summary:
        print(f"\n{'tool':24}{'n':>6}{'acc orig':>10}{'acc tool':>10}{'gain':>9}{'net':>6}")
        for t, g in summary["per_tool"].items():
            print(f"{t:24}{g['n']:>6}{pct(g['accuracy_original']):>10}{pct(g['accuracy_tool_applied']):>10}"
                  f"{g['accuracy_gain']:>+9.1%}{g['net_correct_gain']:>+6d}")
    print(f"\nsummary: {out}")
    return summary


def main():
    args = parse_arguments()
    if args.output_dir is None:
        root = os.environ.get("REMOTE_QWEN3_OUTPUT_ROOT", "/work/u1501463/LALM_UQ/qwen3_uq")
        if not args.subset_dir:
            raise SystemExit("Pass --output_dir (no --subset_dir to name the default one after).")
        args.output_dir = Path(root) / args.subset_dir.expanduser().resolve().name
    tag = args.tag or Path(args.model.rstrip("/")).name
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_paths = {side: args.output_dir / f"{tag}_{result_label(side, args.context)}{RESULT_SUFFIX}" for side in SIDES}

    if not args.summary_only:
        orig_path, tool_path = subset_paths(args)
        subsets = {"original": load_subset(str(orig_path)), "tool_applied": load_subset(str(tool_path))}
        if args.limit:
            subsets = {side: items[: args.limit] for side, items in subsets.items()}
        if [i["id"] for i in subsets["original"]] != [i["id"] for i in subsets["tool_applied"]]:
            raise SystemExit("original and tool-applied subsets must list the same ids in the same order")
        args.subsets = subsets
        args.original_rep = original_representatives(args, subsets)
        if args.audio_token is None:
            args.audio_token = AUDIO_TOKEN if "qwen2.5" in args.model.lower() else QWEN3_OMNI_AUDIO_TOKEN
        args.chains = load_chains(args) if args.context != "tool_only" else {}
        if args.context != "tool_only":
            missing = [i["id"] for i in subsets["tool_applied"] if not args.chains.get(i["id"])]
            if missing:
                raise SystemExit(f"--context {args.context} needs manifest.json with each item's tool chain; "
                                 f"{len(missing)} item(s) have none (e.g. {missing[0]})")
        # The agent's tool catalogue: every tool the dataset applies, fixed for the run.
        args.tool_names = sorted({s["tool"] for c in args.chains.values() for s in c})
        if args.backend == "llamacpp":
            run_llamacpp(args, subsets, out_paths, path_remaps(args))
        else:
            llm = build_llm(args)
            run(args, llm, subsets, out_paths, path_remaps(args))
    if set(args.sides) != set(SIDES):
        print(f"--sides {' '.join(args.sides)}: skipping the paired summary")
        return
    summarize(args, out_paths, tag)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Progress is saved; rerun the same command to resume.")
        raise SystemExit(130)
