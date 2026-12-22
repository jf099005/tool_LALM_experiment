"""Subsets + report for run_ab.sh (UniPASE / RE-USE vs human_voice_enhance on low-P items).

  compare.py subsets   write ml_eval/ab/uq_<model>/{original,tool_applied}_subset.json
  compare.py report    paired comparison on the items all three enhancers have -> ml_eval/ab/report.txt
"""
from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lowp_rounds"))
import lowp_helper as h  # noqa: E402

AB = Path(os.environ["DATA_ROOT"]) / "ml_eval/ab"
MODELS = ["reuse", "unipase"]


def subsets():
    orig = h.originals()
    items = json.load(open(AB / "items.json"))
    for m in MODELS:
        ids = [it["id"] for it in items if (AB / f"audio_{m}" / f"{it['id']}.wav").exists()]
        h.write_subset(AB / f"uq_{m}", ids, orig, {i: str(AB / f"audio_{m}" / f"{i}.wav") for i in ids})
        print(f"{m}: {len(ids)}/{len(items)} enhanced clips")


def cm(g):
    c = collections.Counter(("T" if o else "F") + "->" + ("T" if t else "F") for o, t in g)
    return c


def block(name, g):
    """g: list of (dP, correct_orig, correct_tool)."""
    n = len(g)
    if not n:
        return f"{name:<12} n=0"
    c = cm([(o, t) for _, o, t in g])
    return (f"{name:<12}{n:>5} {sum(d for d, _, _ in g) / n:+.3f}  {sum(d >= 0.2 for d, _, _ in g) / n:6.1%}"
            f"  {c['T->T'] / n:6.1%} {c['T->F'] / n:6.1%} {c['F->T'] / n:6.1%} {c['F->F'] / n:6.1%}"
            f"  {(c['T->T'] + c['T->F']) / n:5.1%}->{(c['T->T'] + c['F->T']) / n:5.1%}  {c['F->T'] - c['T->F']:+d}")


def report():
    p = h.base_p()
    orig = h.originals()
    hve = {}
    for line in open(h.WORK / "lowp_results.jsonl"):
        r = json.loads(line)
        if r["tool"] == "human_voice_enhance":
            hve.setdefault(r["id"], (r["dP"], r["correct_orig"], r["correct_tool"]))
    res = {"human_voice_enhance": hve}
    for m in MODELS:
        out = h.results(AB / f"uq_{m}" / f"{h.TAG}_tool_applied{h.SUFFIX}")
        res[m] = {i: (h.ptrue(r) - p[i][0], p[i][1], bool(r.get("correct")))
                  for i, r in out.items() if h.ptrue(r) is not None and i in p}
    names = list(res)
    ids = sorted(set.intersection(*(set(v) for v in res.values())))
    hdr = "model          n   meandP P(dP>=.2)   T->T   T->F   F->T   F->F   acc o->t      net"
    L = [f"UniPASE / RE-USE vs human_voice_enhance (DeepFilterNet3), Qwen3-Omni IQ2_M, low-P items",
         f"paired items (all three scored): {len(ids)}", ""]
    for qt in (None, "sound", "speech"):
        sel = [i for i in ids if qt is None or orig[i].get("question_type") == qt]
        L.append(f"== question_type: {qt or 'all'} ({len(sel)} items)")
        L.append(hdr)
        for nm in names:
            L.append(block(nm[:12], [res[nm][i] for i in sel]))
        L.append("")
    for thr in (0.2, 0.4):
        L.append(f"== filtered dP > {thr} (each model's own pairs)")
        L.append(hdr)
        for nm in names:
            L.append(block(nm[:12], [res[nm][i] for i in ids if res[nm][i][0] > thr]))
        L.append("")
    L.append("== head to head (same item): share where row model has higher dP than column model")
    for a in names:
        L.append(f"{a:<22}" + "  ".join(
            f"{b[:10]}: {sum(res[a][i][0] > res[b][i][0] for i in ids) / max(1, len(ids)):5.1%}"
            for b in names if b != a))
    L.append("")
    for m in MODELS:
        tf = AB / f"audio_{m}" / "timing.jsonl"
        if tf.exists():
            recs = [json.loads(x) for x in open(tf)]
            secs = sorted(r["sec"] for r in recs if "sec" in r)
            errs = sum("error" in r for r in recs)
            if secs:
                L.append(f"{m}: median {secs[len(secs) // 2]:.2f} s/clip, {errs} errors")
    txt = "\n".join(L)
    (AB / "report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    {"subsets": subsets, "report": report}[sys.argv[1]]()
