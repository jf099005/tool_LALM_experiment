"""Frozen Qwen3-Omni (llama-server) answers the MCQ on every audio condition -> qa.jsonl (resumable).

Prompt = uq/tool_context.py's tool_only prompt (one audio, not told about corruption or tool), greedy,
same `correct` rule as uq/qwen3_uq_benchmark.py. Also stores p_correct: probability of the right option
letter at the first answer token, normalised over the option letters.
"""
import argparse, base64, json, math, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uq"))
import tool_context
from qwen3_uq_benchmark import (DEFAULT_SYSTEM_PROMPT, QWEN3_OMNI_AUDIO_TOKEN, _NEUTRAL_SAMPLING, _completions, _post,
                                llamacpp_media_marker)

URL = "http://127.0.0.1:8080"
# Order = priority: if stopped early, the main comparison is complete first.
CONDITIONS = """clean/none silence/none
noise/none noise/denoise_ss noise/denoise_wiener noise/human_voice_enhance noise/speech_enhance noise/remove_bg_sound
pad/none pad/clipping pad/trim_60
stretch_x2/none stretch_x2/time_stretch stretch_x2/time_stretch_hq
stretch_x0.5/none stretch_x0.5/time_stretch stretch_x0.5/time_stretch_hq
speed_x2/none speed_x2/time_stretch speed_x2/change_speed
pad/mismatch_denoise stretch_x2/mismatch_denoise stretch_x0.5/mismatch_denoise speed_x2/mismatch_denoise""".split()


def ask(item, cond, wav, marker):
    prompt, _, _ = tool_context.build("tool_only", "original", item, str(wav), str(wav), None,
                                      system_prompt=DEFAULT_SYSTEM_PROMPT, tool_names=None,
                                      audio_token=QWEN3_OMNI_AUDIO_TOKEN)
    out = _completions(_post(URL + "/completion", {
        "prompt": {"prompt_string": prompt.replace(QWEN3_OMNI_AUDIO_TOKEN, marker),
                   "multimodal_data": [base64.b64encode(wav.read_bytes()).decode()]},
        "cache_prompt": True, **_NEUTRAL_SAMPLING, "temperature": 0.0, "n_predict": 48, "n_probs": 20}, timeout=300))[0]
    pred = out["content"].strip()
    letters = [c[0] for c in item["choice"]]
    p = dict.fromkeys(letters, 0.0)
    for t in (out.get("completion_probabilities") or [{}])[0].get("top_logprobs", []):
        if t["token"].strip() in p:
            p[t["token"].strip()] += math.exp(t["logprob"])
    tot = sum(p.values())
    return {"id": item["id"], "condition": cond, "prediction": pred, "correct": item["answer"].strip() in pred,
            "letter_correct": pred[:1] == item["answer"][0], "p_correct": p[item["answer"][0]] / tot if tot else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, help="first N items only (speed test)")
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    items = json.loads((a.out / "items.json").read_text(encoding="utf-8"))[: a.limit]
    res = a.out / "qa.jsonl"
    done = {(r["id"], r["condition"]) for r in map(json.loads, res.open())} if res.exists() else set()
    todo = [(i, c, a.out / c / f"{i['id']}.wav") for c in a.conditions for i in items if (i["id"], c) not in done]
    missing = [t for t in todo if not t[2].exists()]
    todo = [t for t in todo if t[2].exists()]
    print(f"done {len(done)}, to do {len(todo)}, missing audio {len(missing)}", flush=True)
    marker, _ = llamacpp_media_marker(URL)
    with ThreadPoolExecutor(a.concurrency) as pool, res.open("a", encoding="utf-8") as f:
        for n, r in enumerate(pool.map(lambda t: ask(*t, marker), todo), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(todo)}", flush=True)
    print("qa done", flush=True)
