"""LLM tool gate: judge from the QA text alone whether an ML audio tool would help answer it.

Two modes, both one forward pass per call, scored from the first generated token's logprobs:
  gate    "Would listening to <tool>(<params>)'s output make this question easier to answer
          correctly? Yes/No"  -> score = P(Yes) / (P(Yes) + P(No))
  choice  forced choice: the LLM picks the most helpful of the ML tool options (lettered)
          -> distribution over options, pick = argmax  (no "none" option)

Backends (text only, no audio):
  llamacpp  a running llama-server (Qwen3-Omni-30B-A3B GGUF, e.g. IQ2_M; no --mmproj needed)
  vllm      in-process vLLM (Qwen2.5-Omni-3B thinker)

CLI (used for the evaluation; plan_gated_ml_tools.py imports the module):
    python llm_tool_gate.py --mode gate --backend llamacpp --items items.json --out out.jsonl [--with_answer]
items.json: [{id, question, choice, answer, tool, params}]  (choice mode ignores tool/params)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

# The ML tools of tool_config_local_ml.json and the parameter values they are drawn from.
ML_OPTIONS: List[dict] = [
    {"tool": "human_voice_enhance", "params": {},
     "desc": "speech enhancement (DeepFilterNet): suppresses background noise so human voices are clearer; "
             "non-speech sounds are treated as noise and attenuated"},
    {"tool": "super_resolution", "params": {"model_name": "basic"},
     "desc": "audio super-resolution (AudioSR, general model): restores high-frequency detail of a band-limited "
             "or low-quality recording; the sound content itself is unchanged"},
    {"tool": "super_resolution", "params": {"model_name": "speech"},
     "desc": "audio super-resolution (AudioSR, speech model): restores high-frequency detail of band-limited "
             "speech; the sound content itself is unchanged"},
]
for _t in ("vocals", "background sound", "background music", "noise"):
    ML_OPTIONS.append({"tool": "extract_target", "params": {"target_description": _t},
                       "desc": f"source separation (SAM-Audio): keeps ONLY the {_t} and removes every other sound"})
    ML_OPTIONS.append({"tool": "remove_target", "params": {"target_description": _t},
                       "desc": f"source separation (SAM-Audio): removes the {_t} and keeps every other sound"})
LETTERS = "ABCDEFGHIJKLMNOP"

SYSTEM = ("You are an expert in audio signal processing. You help build training data for an audio "
          "question-answering model that can call audio-processing tools before answering.")


def option_key(tool: str, params: dict) -> str:
    return tool + ("" if not params else ":" + ",".join(f"{k}={v}" for k, v in sorted(params.items())))


def describe(tool: str, params: dict) -> str:
    for o in ML_OPTIONS:
        if o["tool"] == tool and o["params"] == params:
            return o["desc"]
    raise KeyError(option_key(tool, params))


def _qa_block(item: dict, with_answer: bool) -> str:
    s = f"Question: {item['question']}\nChoices:\n" + "\n".join(item.get("choice", []))
    if with_answer:
        s += f"\nCorrect answer: {item['answer']}"
    return s


def gate_prompt(item: dict, tool: str, params: dict, with_answer: bool) -> str:
    call = option_key(tool, params).replace(":", " with ")
    user = (
        "An audio clip comes with this multiple-choice question.\n"
        f"{_qa_block(item, with_answer)}\n\n"
        f"Candidate tool: {call} -- {describe(tool, params)}.\n\n"
        "If the model listened to this tool's output instead of the original clip, would it be EASIER to "
        "answer the question correctly? Think about whether the tool keeps, cleans up, or removes the sounds "
        "the question is about.\nAnswer with exactly one word: Yes or No."
    )
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def choice_prompt(item: dict, with_answer: bool) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {option_key(o['tool'], o['params']).replace(':', ' with ')} -- {o['desc']}"
                     for i, o in enumerate(ML_OPTIONS))
    user = (
        "An audio clip comes with this multiple-choice question.\n"
        f"{_qa_block(item, with_answer)}\n\n"
        "Exactly one of these audio tools will be applied to the clip before the question is answered:\n"
        f"{opts}\n\n"
        "Which tool's output would make the question EASIEST to answer correctly? "
        "Answer with the option letter only."
    )
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def p_yes(top: Optional[Dict[str, float]]) -> Optional[float]:
    if not top:
        return None
    y = sum(math.exp(lp) for t, lp in top.items() if t.strip().lower() == "yes")
    n = sum(math.exp(lp) for t, lp in top.items() if t.strip().lower() == "no")
    return y / (y + n) if y + n > 0 else None


def letter_dist(top: Optional[Dict[str, float]]) -> Optional[List[float]]:
    if not top:
        return None
    p = [0.0] * len(ML_OPTIONS)
    for t, lp in top.items():
        s = t.strip().rstrip(".").upper()
        if len(s) == 1 and s in LETTERS[: len(ML_OPTIONS)]:
            p[LETTERS.index(s)] += math.exp(lp)
    z = sum(p)
    return [v / z for v in p] if z > 0 else None


# ---------------------------------------------------------------------------
# Backends: first-token top logprobs for a batch of prompts
# ---------------------------------------------------------------------------

class LlamaCppBackend:
    name = "qwen3-omni-llamacpp"

    def __init__(self, url: str = "http://127.0.0.1:8080", concurrency: int = 4, model_tag: str = ""):
        self.url = url.rstrip("/") + "/completion"
        self.concurrency = concurrency
        if model_tag:
            self.name = model_tag

    def _one(self, prompt: str) -> Optional[Dict[str, float]]:
        import urllib.request

        payload = {"prompt": prompt, "n_predict": 1, "n_probs": 20, "temperature": 0.0, "cache_prompt": True,
                   "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0}
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.loads(r.read().decode())
        probs = out.get("completion_probabilities") or []
        return {t["token"]: t["logprob"] for t in probs[0].get("top_logprobs", [])} if probs else None

    def first_token_logprobs(self, prompts: List[str]) -> List[Optional[Dict[str, float]]]:
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(self._one, prompts))


class VllmBackend:
    def __init__(self, model: str, gpu_memory_utilization: float = 0.82, max_model_len: int = 2048,
                 quantization: Optional[str] = "fp8"):
        from vllm import LLM, SamplingParams

        # fp8: Qwen2.5-Omni-3B in bf16 leaves no KV-cache room on the 12 GB card (as in run_500k_pipeline.sh)
        self.name = Path(model).name + (f"-{quantization}" if quantization else "")
        kw = {"quantization": quantization} if quantization else {}
        if "omni" in model.lower():  # see qwen25_with_tool_chain_evaluation.mm_memory_kwargs
            kw.update({"limit_mm_per_prompt": {"audio": 1, "image": 1, "video": 0},
                       "mm_processor_kwargs": {"max_pixels": 64 * 28 * 28}})
        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       trust_remote_code=True, mm_processor_cache_gb=0, max_num_seqs=128, **kw)
        self.sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)

    def first_token_logprobs(self, prompts: List[str]) -> List[Optional[Dict[str, float]]]:
        outs = self.llm.generate(prompts, self.sp, use_tqdm=False)
        res = []
        for o in outs:
            lp = o.outputs[0].logprobs
            res.append({v.decoded_token: v.logprob for v in lp[0].values()} if lp else None)
        return res


def make_backend(kind: str, model: str = "", url: str = "http://127.0.0.1:8080", concurrency: int = 4):
    if kind == "llamacpp":
        return LlamaCppBackend(url, concurrency, model_tag=model)
    if kind == "vllm":
        return VllmBackend(model)
    raise ValueError(kind)


def judge_gate(backend, items: List[dict], with_answer: bool) -> List[Optional[float]]:
    return [p_yes(t) for t in backend.first_token_logprobs(
        [gate_prompt(it, it["tool"], it.get("params") or {}, with_answer) for it in items])]


def judge_choice(backend, items: List[dict], with_answer: bool) -> List[Optional[List[float]]]:
    return [letter_dist(t) for t in backend.first_token_logprobs([choice_prompt(it, with_answer) for it in items])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate", "choice"], required=True)
    ap.add_argument("--backend", choices=["llamacpp", "vllm"], required=True)
    ap.add_argument("--model", default="", help="vllm: model path; llamacpp: tag recorded in the output")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--with_answer", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    items = json.load(open(a.items))
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["key"] for l in open(a.out) if l.strip()}
    key = lambda it: f"{it['id']}|{option_key(it.get('tool', ''), it.get('params') or {})}" if a.mode == "gate" else it["id"]  # noqa: E731
    todo = [it for it in items if key(it) not in done]
    print(f"{len(items)} items, {len(todo)} to do", file=sys.stderr)
    be = make_backend(a.backend, a.model, a.url, a.concurrency)
    from tqdm import tqdm

    with open(a.out, "a") as f, tqdm(total=len(todo)) as bar:
        for s in range(0, len(todo), a.batch):
            chunk = todo[s:s + a.batch]
            res = judge_gate(be, chunk, a.with_answer) if a.mode == "gate" else judge_choice(be, chunk, a.with_answer)
            for it, r in zip(chunk, res):
                rec = {"key": key(it), "id": it["id"], "model": be.name, "with_answer": a.with_answer}
                if a.mode == "gate":
                    rec.update(tool=it["tool"], params=it.get("params") or {}, p_yes=r)
                else:
                    rec.update(dist=r, pick=None if r is None else option_key(**{k: ML_OPTIONS[max(range(len(r)), key=r.__getitem__)][k] for k in ("tool", "params")}))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            bar.update(len(chunk))


if __name__ == "__main__":
    main()
