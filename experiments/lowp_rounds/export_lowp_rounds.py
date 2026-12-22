"""Export the low-P tool-sampling rounds on the 50k set (experiments/lowp_rounds/) as an item set for the
cluster, in the same layout as uq_threshold_confusion.py --export-dir:

  <export_dir>/original_subset.json, tool_applied_subset.json, manifest.json, filter.json,
               original/<base id>/original.wav, tool_applied/<item id>/tool_applied.wav,
               base_ptrue_50k.json   (Qwen3 base P(True) + correctness for all 50k questions)

One item per scored (question, round) pair; item id = "<question id>__r<round>". A question
sampled in several rounds appears once per round (its original audio is stored once).
All audio paths point inside <export_dir>; qwen3_uq_benchmark.py re-roots them on the cluster
from filter.json's export_dir.

  python export_lowp_rounds.py                          # all scored pairs
  python export_lowp_rounds.py --min-dp 0.2             # only pairs with dP(True) >= 0.2
  python export_lowp_rounds.py --min-dp 0.2 --correct-after   # ... and correct with the tool
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lowp_helper as h  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-dp", type=float, default=None, help="keep pairs with dP(True) >= this")
    ap.add_argument("--correct-after", action="store_true", help="keep only pairs answered correctly with the tool")
    ap.add_argument("--export-dir", type=Path, default=None)
    a = ap.parse_args()

    name = "audiomcq50k_lowp_ptrue_lt0.8"
    if a.min_dp is not None:
        name += f"_dp_ge{a.min_dp}"
    if a.correct_after:
        name += "_correct"
    export_dir = (a.export_dir or Path(os.environ["DATA_ROOT"]) / "exports" / name).expanduser().resolve()

    rows = [json.loads(line) for line in open(h.WORK / "lowp_results.jsonl", encoding="utf-8")]
    if a.min_dp is not None:
        rows = [r for r in rows if r["dP"] >= a.min_dp]
    if a.correct_after:
        rows = [r for r in rows if r["correct_tool"]]
    if not rows:
        raise SystemExit("no pairs left after filtering")

    orig = h.originals()
    # tool audio per (round, question): rebuilt rounds from their build dirs, r1 non-target tools
    # from the original 50k build (same as lowp_helper.round_records)
    build_dirs = {1: Path(os.environ["DATA_ROOT"]) / "datasets/audiomcq_strong_50k_tool_applied_ml40_hyb"}
    for r in {r["round"] for r in rows} - {1}:
        build_dirs[r] = Path(os.environ["DATA_ROOT"]) / f"datasets/audiomcq_strong_50k_lowp_r{r}"
    tool_audio = {r: {i: v[2] for i, v in h.round_records(r, d).items()} for r, d in build_dirs.items()}

    export_dir.mkdir(parents=True, exist_ok=True)

    def place(src, dst):
        src, dst = Path(src), export_dir / dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        return str(dst)

    out_o, out_t, manifest, ref = [], [], [], []
    for k, r in enumerate(rows, 1):
        qid, rnd = r["id"], r["round"]
        iid = f"{qid}__r{rnd}"
        o_path = place(orig[qid]["audio_path"], f"original/{qid}/original.wav")
        t_path = place(tool_audio[rnd][qid], f"tool_applied/{iid}/tool_applied.wav")
        o = dict(orig[qid], id=iid, audio_path=o_path, audio_url=o_path)
        out_o.append(o)
        out_t.append(dict(o, audio_path=t_path, audio_url=t_path))
        manifest.append({"id": iid, "base_id": qid, "round": rnd, "original_audio": o_path,
                         "tool_applied_audio": t_path,
                         "tool_chain": [{"tool": r["tool"], "parameters": r["params"], "output_path": t_path}]})
        ref.append({"id": iid, "base_id": qid, "round": rnd, "tool": r["tool"], "params": r["params"],
                    "p_true_original": r["p_orig"], "p_true_tool_applied": r["p_tool"], "delta": r["dP"],
                    "correct_original": r["correct_orig"], "correct_tool_applied": r["correct_tool"]})
        if k % 250 == 0 or k == len(rows):
            print(f"  copying audio: {k}/{len(rows)} items", flush=True)

    def dump(obj, fname):
        (export_dir / fname).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")

    dump(out_o, "original_subset.json")
    dump(out_t, "tool_applied_subset.json")
    dump(manifest, "manifest.json")
    dump({qid: {"p_true": p, "correct": c} for qid, (p, c) in h.base_p().items()}, "base_ptrue_50k.json")
    desc = "Qwen3-Omni IQ2_M base P(True) < 0.8; one random tool per round (r1 = original 50k draw)"
    if a.min_dp is not None:
        desc += f"; dP(True) >= {a.min_dp}"
    if a.correct_after:
        desc += "; correct after the tool"
    dump({"filter": desc, "metric": "p_true", "threshold": a.min_dp, "on": "delta",
          "model": h.TAG, "source": str(h.WORK), "export_dir": str(export_dir),
          "n_items": len(rows), "n_questions": len({r["id"] for r in rows}), "items": ref}, "filter.json")
    print(f"exported {len(rows)} items ({len({r['id'] for r in rows})} questions) -> {export_dir}")


if __name__ == "__main__":
    main()
