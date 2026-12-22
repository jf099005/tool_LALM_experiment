"""Helper for run_lowp_rounds.sh: tool sampling only where the base model is unsure.

Policy (from tool_selection/conditional_and_policy.py, condition A1): a tool is only sampled for
items whose Qwen3-Omni (IQ2_M) base P(True) < 0.8; items at >= 0.8 are skipped.

Data (all under $DATA_ROOT):
  pool   datasets/audiomcq_strong_50k_tool_applied_ml40  original 50k build (seed 0, local_ml config,
         SAM-Audio backend for extract/remove_target)
  base   exp/qwen3_llamacpp/strong50k_rand40k_IQ2_M      Qwen3 results for 40k of those (both sides)
  work   exp/qwen3_llamacpp/lowp_rounds                  everything this script writes

Rounds: r1 = the original seed-0 draw of the 50k build (non-target tools reuse the old audio,
and their old tool-side result when already scored; extract/remove_target are rebuilt with
the hybrid backend); r>=2 = fresh draws (seed r, local_ml_nosr config) over the low-P items.

Subcommands: base_subset | lowp_ids | round_subset R BUILD_DIR | report
"""
from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

DATA = Path(os.environ["DATA_ROOT"])
POOL = DATA / "datasets/audiomcq_strong_50k_tool_applied_ml40"
BASE = DATA / "exp/qwen3_llamacpp/strong50k_rand40k_IQ2_M"
WORK = DATA / "exp/qwen3_llamacpp/lowp_rounds"
TAG = "Qwen3-Omni-30B-A3B-Instruct-IQ2_M"
SUFFIX = "_uq_results_no_tool_chain_results.json"
THRESH = 0.8
TARGET_TOOLS = {"extract_target", "remove_target"}


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jdump(obj, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def results(path):
    """Final results json, plus the .partial progress file if the run was cut short."""
    out = {}
    path = Path(path)
    if path.exists():
        for r in jload(path):
            out[r["id"]] = r
    part = Path(f"{path}.partial.jsonl")  # qwen25_with_tool_chain_evaluation.partial_path
    if part.exists():
        for line in part.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:  # line cut off by a kill
                continue
            out.setdefault(e["id"], e)
    return out


def ptrue(r):
    return ((r or {}).get("uncertainty") or {}).get("p_true")


def originals():
    return {e["id"]: e for e in jload(POOL / "original_subset.json")}


def with_audio(entry, audio):
    e = dict(entry)
    e["audio_url"] = e["audio_path"] = audio
    return e


def write_subset(d, ids, orig, tool_audio):
    d = Path(d)
    jdump([orig[i] for i in ids], d / "original_subset.json")
    jdump([with_audio(orig[i], tool_audio[i]) for i in ids], d / "tool_applied_subset.json")


def base_subset():
    orig = originals()
    done = set(results(BASE / f"{TAG}_original{SUFFIX}"))
    ids = [i for i in orig if i not in done]
    write_subset(WORK / "base10k", ids, orig, {i: orig[i]["audio_path"] for i in ids})
    print(f"base10k: {len(ids)} unscored originals")


def base_p():
    p = {}
    for f in (BASE / f"{TAG}_original{SUFFIX}", WORK / "base10k" / f"{TAG}_original{SUFFIX}"):
        for i, r in results(f).items():
            if ptrue(r) is not None:
                p[i] = (ptrue(r), bool(r.get("correct")))
    return p


def lowp_ids():
    p = base_p()
    orig = originals()
    low = [i for i in orig if i in p and p[i][0] < THRESH]
    old_tool = {r["id"]: r["tool_chain"][0]["tool"] for r in jload(POOL / "manifest.json")}
    jdump(low, WORK / "lowp_ids.json")
    jdump([i for i in low if old_tool.get(i) in TARGET_TOOLS], WORK / "r1_rebuild_ids.json")
    print(f"base P(True) known for {len(p)}/{len(orig)}; low (<{THRESH}): {len(low)} "
          f"({len(low) / max(1, len(p)):.1%}); r1 target-tool rebuilds: "
          f"{sum(old_tool.get(i) in TARGET_TOOLS for i in low)}")


def build_records(build_dir):
    """Finished records of a (possibly interrupted) build_dataset.py --workers>1 run."""
    recs = {}
    f = Path(build_dir) / ".records_parallel.jsonl"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("record"):
                recs[row["record"]["id"]] = row["record"]
    return recs


def round_records(r, build_dir):
    """id -> (tool, params, tool_audio) for round r."""
    low = jload(WORK / "lowp_ids.json")
    new = build_records(build_dir)
    out = {}
    if r == 1:
        old = {x["id"]: x for x in jload(POOL / "manifest.json")}
        for i in low:
            rec = new.get(i) if old[i]["tool_chain"][0]["tool"] in TARGET_TOOLS else old[i]
            if rec:
                out[i] = rec
    else:
        out = {i: new[i] for i in low if i in new}
    return {i: (rec["tool_chain"][0]["tool"], rec["tool_chain"][0]["parameters"], rec["tool_applied_audio"])
            for i, rec in out.items()}


def round_subset(r, build_dir):
    r = int(r)
    orig = originals()
    rr = round_records(r, build_dir)
    jdump({i: [t, p] for i, (t, p, _) in rr.items()}, WORK / f"r{r}" / "tools.json")
    # r1: tool sides already scored in the 40k run (non-target tools) are reused, not rescored
    skip = set()
    if r == 1:
        old_t = results(BASE / f"{TAG}_tool_applied{SUFFIX}")
        skip = {i for i, (t, _, _) in rr.items() if t not in TARGET_TOOLS and i in old_t}
    ids = [i for i in rr if i not in skip]
    write_subset(WORK / f"r{r}", ids, orig, {i: rr[i][2] for i in ids})
    print(f"r{r}: {len(rr)} low-P items with a tool, {len(ids)} to score ({len(skip)} reused)")


def report():
    p = base_p()
    old_t = results(BASE / f"{TAG}_tool_applied{SUFFIX}")
    rows = []
    for d in sorted((x for x in WORK.glob("r[0-9]*") if x.is_dir()), key=lambda x: int(x.name[1:])):
        r = int(d.name[1:])
        if not (d / "tools.json").exists():
            continue
        tools = jload(d / "tools.json")
        res = results(d / f"{TAG}_tool_applied{SUFFIX}")
        for i, (t, prm) in tools.items():
            tr = res.get(i) or (old_t.get(i) if r == 1 and t not in TARGET_TOOLS else None)
            if tr is None or ptrue(tr) is None or i not in p:
                continue
            rows.append({"id": i, "round": r, "tool": t, "params": prm, "p_orig": p[i][0],
                         "correct_orig": p[i][1], "p_tool": ptrue(tr), "correct_tool": bool(tr.get("correct")),
                         "dP": ptrue(tr) - p[i][0]})
    with open(WORK / "lowp_results.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    low = jload(WORK / "lowp_ids.json")
    lines = [f"Low-P (base P(True) < {THRESH}) tool sampling, Qwen3-Omni IQ2_M",
             f"items with base P(True): {len(p)}; low-P: {len(low)} ({len(low) / max(1, len(p)):.1%}); "
             f"scored (item, tool) pairs: {len(rows)}", ""]
    by_round = collections.defaultdict(list)
    for row in rows:
        by_round[row["round"]].append(row)
    lines.append("round   n     mean dP   P(dP>=0.2)  acc orig -> tool")
    for r, g in sorted(by_round.items()):
        n = len(g)
        lines.append(f"r{r:<5} {n:<6}{sum(x['dP'] for x in g) / n:+8.3f}   {sum(x['dP'] >= 0.2 for x in g) / n:8.1%}"
                     f"     {sum(x['correct_orig'] for x in g) / n:.1%} -> {sum(x['correct_tool'] for x in g) / n:.1%}")
    lines += ["", "tool                      n     mean dP   P(dP>=0.2)  P(F->T)  P(T->F)"]
    by_tool = collections.defaultdict(list)
    for row in rows:
        key = row["tool"]
        if row["tool"] in TARGET_TOOLS:
            key += ":" + row["params"].get("target_description", "")
        by_tool[key].append(row)
    for t, g in sorted(by_tool.items(), key=lambda kv: -sum(x["dP"] for x in kv[1]) / len(kv[1])):
        n = len(g)
        lines.append(f"{t:<26}{n:<6}{sum(x['dP'] for x in g) / n:+8.3f}   {sum(x['dP'] >= 0.2 for x in g) / n:8.1%}"
                     f"  {sum((not x['correct_orig']) and x['correct_tool'] for x in g) / n:6.1%}"
                     f"  {sum(x['correct_orig'] and not x['correct_tool'] for x in g) / n:6.1%}")
    # best-of-k oracle per item over its sampled tools
    per_item = collections.defaultdict(list)
    for row in rows:
        per_item[row["id"]].append(row)
    lines += ["", "per-item oracle over the sampled tools (items with k tools scored)"]
    for k in sorted({len(v) for v in per_item.values()}):
        g = [v for v in per_item.values() if len(v) >= k]
        best = [max(x["dP"] for x in v[:k]) for v in g]
        lines.append(f"  k={k}: items {len(g)}, mean best dP {sum(best) / len(best):+.3f}, "
                     f"any dP>=0.2 {sum(b >= 0.2 for b in best) / len(best):.1%}")
    txt = "\n".join(lines)
    (WORK / "report.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"base_subset": base_subset, "lowp_ids": lowp_ids, "round_subset": round_subset, "report": report}[cmd](*rest)
