"""Plan the ML-tool part of a dataset with an LLM gate (llm_tool_gate.py).

For each of --n slots: draw a random (question, ML tool + parameters) pair -> ask the LLM whether
the tool helps answer the question (score = P(Yes)) -> accept if score >= --threshold, else draw a
NEW question and tool and ask again, up to --max_attempts. A slot that exhausts its attempts takes
the best-scored candidate it saw (label `best_gate_score_fallback`); only if that question was taken
meanwhile, forced choice on its last-drawn question (label `forced_choice_fallback`; forced choice
scored worse than a random tool in the gate evaluation). Each accepted question is used once; questions are drawn from --pool
minus --exclude_dataset's questions (the part of the dataset that is kept). Slots are processed
in rounds so the LLM sees large batches.

Output (--output_dir):
    input.json      build_dataset.py --input-json items: the question + force_tools/force_params +
                    `gate` {method, model, score, threshold, attempts, with_answer, prompt}
    gate_log.jsonl  every judgment (accepted or not)
    plan_summary.json

    python plan_gated_ml_tools.py --pool uq_subset.json --exclude_dataset OLD_50K_DIR --exclude_tools_mode ml \
        --n 20082 --backend llamacpp --model qwen3-omni-IQ2_M --threshold 0.9 --output_dir OUT
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_tool_gate as g  # noqa: E402

ML_TOOLS = {"human_voice_enhance", "super_resolution", "extract_target", "remove_target"}


def question_key(item: dict) -> str:
    """Stable per-question key across builds: AudioMCQ source + row id (uq ids embed a
    build-specific index, e.g. 'audiocaps/80233/29401' -> 'audiocaps/80233')."""
    sid = item.get("source_id") or item["id"]
    parts = sid.split("/")
    return "/".join(parts[:2]) if len(parts) >= 3 else sid


def option_weights(mode: str) -> list:
    """Sampling weight of each ML option. 'tool_uniform' reproduces the 50k build: each ML tool
    equally likely, its parameter uniform within the tool."""
    if mode == "option_uniform":
        return [1.0] * len(g.ML_OPTIONS)
    per_tool = collections.Counter(o["tool"] for o in g.ML_OPTIONS)
    return [1.0 / per_tool[o["tool"]] for o in g.ML_OPTIONS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="uq_subset.json-shaped question pool")
    ap.add_argument("--pool_filter", default="strong", help="audio_contribution to keep ('' = all)")
    ap.add_argument("--exclude_dataset", help="dataset dir whose non-ML (kept) items' questions are excluded")
    ap.add_argument("--exclude_uq_subset", help="uq_subset.json the --exclude_dataset was built from (id -> source_id)")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--backend", choices=["llamacpp", "vllm"], required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--max_attempts", type=int, default=8)
    ap.add_argument("--with_answer", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--weights", choices=["tool_uniform", "option_uniform"], default="tool_uniform")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output_dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    pool = json.load(open(a.pool, encoding="utf-8"))
    if a.pool_filter:
        pool = [q for q in pool if q.get("audio_contribution") == a.pool_filter]
    excluded = set()
    if a.exclude_dataset:
        # Ids are build-specific (they embed a row index), so match questions by a stable key
        # (source + AudioMCQ row), mapping the excluded build's ids through its own uq_subset.
        if not a.exclude_uq_subset:
            sys.exit("--exclude_dataset needs --exclude_uq_subset (the uq_subset.json that build was made from)")
        key_of = {q["id"]: question_key(q) for q in json.load(open(a.exclude_uq_subset, encoding="utf-8"))}
        man = json.load(open(Path(a.exclude_dataset) / "manifest.json", encoding="utf-8"))
        kept = [r["id"] for r in man if not ML_TOOLS & {s["tool"] for s in r["tool_chain"]}]
        missing = [i for i in kept if i not in key_of]
        if missing:
            sys.exit(f"{len(missing)} kept ids not in --exclude_uq_subset, e.g. {missing[:3]}")
        excluded = {key_of[i] for i in kept}
    pool = [q for q in pool if question_key(q) not in excluded]
    print(f"pool: {len(pool)} questions after excluding {len(excluded)} kept (non-ML) questions; need {a.n}", flush=True)
    if len(pool) < a.n:
        sys.exit("pool smaller than --n")

    opts = g.ML_OPTIONS
    keys = [g.option_key(o["tool"], o["params"]) for o in opts]
    weights = option_weights(a.weights)
    by_id = {q["id"]: q for q in pool}
    available = dict(by_id)                      # not yet accepted
    tried = collections.defaultdict(set)         # question id -> option indices already judged
    backend = g.make_backend(a.backend, a.model, a.url, a.concurrency)

    slots = [{"slot": i, "attempts": 0, "last_q": None} for i in range(a.n)]
    accepted, open_slots = [], list(slots)
    log = open(a.output_dir / "gate_log.jsonl", "w")
    t0, rnd = time.time(), 0
    while open_slots:
        rnd += 1
        # one fresh candidate per open slot; a question appears at most once per round
        ids = list(available)
        rng.shuffle(ids)
        cands, used = [], set()
        it = iter(ids)
        for s in open_slots:
            for qid in it:
                if qid in used:
                    continue
                left = [k for k in range(len(opts)) if k not in tried[qid]]
                if not left:
                    continue
                k = rng.choices(left, weights=[weights[j] for j in left])[0]
                used.add(qid)
                cands.append((s, qid, k))
                break
        if not cands:
            print("no untried (question, option) pairs left; stopping")
            break
        scores = []
        B = 2048
        for b in range(0, len(cands), B):
            chunk = cands[b:b + B]
            scores += g.judge_gate(backend, [{**available[q], "tool": opts[k]["tool"], "params": opts[k]["params"]}
                                             for _, q, k in chunk], a.with_answer)
        still_open = []
        for (s, qid, k), sc in zip(cands, scores):
            tried[qid].add(k)
            s["attempts"] += 1
            s["last_q"] = qid
            if sc is not None and (s.get("best") is None or sc > s["best"][0]):
                s["best"] = (sc, qid, k)
            ok = sc is not None and sc >= a.threshold
            log.write(json.dumps({"round": rnd, "slot": s["slot"], "attempt": s["attempts"], "id": qid,
                                  "option": keys[k], "score": sc, "accepted": ok}) + "\n")
            if ok:
                accepted.append({"slot": s["slot"], "id": qid, "k": k, "score": sc, "attempts": s["attempts"],
                                 "method": "gate_accept"})
                available.pop(qid, None)
        # slots that did not get a candidate this round stay open as well
        got = {id(s) for s, _, _ in cands}
        acc_slots = {x["slot"] for x in accepted}
        for s in open_slots:
            if s["slot"] in acc_slots:
                continue
            if s["attempts"] >= a.max_attempts and id(s) in got:
                still_open.append(("fallback", s))
            else:
                still_open.append(("open", s))
        # exhausted slots: take the best-scored candidate they saw (if its question is still free);
        # else forced choice on their last-drawn question. (Forced choice alone scored worse than a
        # random tool in the gate evaluation, so it is only the last resort.)
        fb = []
        for tag, s in still_open:
            if tag != "fallback":
                continue
            best = s.get("best")
            if best and best[1] in available:
                sc, q, k = best
                available.pop(q)
                accepted.append({"slot": s["slot"], "id": q, "k": k, "score": sc, "attempts": s["attempts"],
                                 "method": "best_gate_score_fallback"})
                log.write(json.dumps({"round": rnd, "slot": s["slot"], "attempt": s["attempts"], "id": q,
                                      "option": keys[k], "score": sc, "accepted": True,
                                      "method": "best_gate_score_fallback"}) + "\n")
            else:
                fb.append(s)
        if fb:
            fq = []
            for s in fb:
                q = s["last_q"] if s["last_q"] in available else next(iter(available), None)
                if q is None:
                    continue
                available.pop(q)
                fq.append((s, q))
            dists = g.judge_choice(backend, [by_id[q] for _, q in fq], a.with_answer) if fq else []
            for (s, q), d in zip(fq, dists):
                if d is None:
                    k, p = rng.choices(range(len(opts)), weights=weights)[0], None
                else:
                    k = max(range(len(d)), key=d.__getitem__); p = d[k]
                accepted.append({"slot": s["slot"], "id": q, "k": k, "score": p, "attempts": s["attempts"],
                                 "method": "forced_choice_fallback"})
                log.write(json.dumps({"round": rnd, "slot": s["slot"], "attempt": s["attempts"], "id": q,
                                      "option": keys[k], "score": p, "accepted": True, "method": "forced_choice_fallback"}) + "\n")
        open_slots = [s for tag, s in still_open if tag == "open"]
        log.flush()
        el = time.time() - t0
        print(f"round {rnd}: {len(cands)} judged, accepted total {len(accepted)}/{a.n}, open {len(open_slots)}, "
              f"pool left {len(available)}, {el / 60:.1f} min", flush=True)

    items = []
    for x in sorted(accepted, key=lambda x: x["slot"]):
        o = opts[x["k"]]
        q = dict(by_id[x["id"]])
        q["force_tools"] = [o["tool"]]
        q["force_params"] = [dict(o["params"])]
        q["gate"] = {"method": x["method"], "model": backend.name, "score": x["score"], "threshold": a.threshold,
                     "attempts": x["attempts"], "max_attempts": a.max_attempts, "with_answer": a.with_answer,
                     "option": keys[x["k"]], "prompt": "llm_tool_gate.v1"}
        items.append(q)
    (a.output_dir / "input.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    att = [x["attempts"] for x in accepted]
    summary = {
        "n_planned": len(items), "n_requested": a.n,
        "methods": collections.Counter(x["method"] for x in accepted),
        "options": collections.Counter(keys[x["k"]] for x in accepted),
        "tools": collections.Counter(opts[x["k"]]["tool"] for x in accepted),
        "judgments": sum(len(v) for v in tried.values()), "mean_attempts": sum(att) / max(len(att), 1),
        "acceptance_rate": sum(x["method"] == "gate_accept" for x in accepted) / max(sum(len(v) for v in tried.values()), 1),
        "minutes": (time.time() - t0) / 60, "args": {k: str(v) for k, v in vars(a).items()},
    }
    (a.output_dir / "plan_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
