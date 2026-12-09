"""Merge the kept (non-ML) part of an existing build with a newly built, LLM-gated ML part.

The kept part is referenced in place (audio paths point into --old_dataset); the ML part was built
by build_dataset.py from plan_gated_ml_tools.py's input.json into --ml_part (its manifest records
carry `gate`). Every record/subset entry gets `part` = "kept_signal" | "gated_ml"; subset entries
of the ML part also carry `gate`.

    python merge_gated_dataset.py --old_dataset OLD --ml_part OUT/ml_part --out OUT
"""
import argparse
import collections
import json
from pathlib import Path

ML_TOOLS = {"human_voice_enhance", "super_resolution", "extract_target", "remove_target"}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old_dataset", type=Path, required=True)
    ap.add_argument("--ml_part", type=Path, nargs="+", required=True,
                    help="build_dataset output dir(s) of the ML part (several when it was built in pieces)")
    ap.add_argument("--old_uq_subset", type=Path, required=True, help="uq_subset.json the old dataset was built from")
    ap.add_argument("--ml_plan", type=Path, required=True, help="plan_gated_ml_tools.py input.json of the ML part")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    old_man = load(a.old_dataset / "manifest.json")
    keep = {r["id"] for r in old_man if not ML_TOOLS & {s["tool"] for s in r["tool_chain"]}}
    new_man = [r for d in a.ml_part for r in load(d / "manifest.json")]
    gate = {r["id"]: r.get("gate") for r in new_man}
    clash = keep & set(gate)
    if clash:
        raise SystemExit(f"{len(clash)} ML-part ids also in the kept part, e.g. {sorted(clash)[:3]}")
    # ids are build-specific, so also compare questions by their stable key
    key = lambda x: "/".join((x.get("source_id") or x["id"]).split("/")[:2])  # noqa: E731
    key_of_old = {q["id"]: key(q) for q in load(a.old_uq_subset)}
    kept_keys = {key_of_old[i] for i in keep}
    # build_dataset drops source_id from its subsets; the plan (input.json) still has it
    key_of_plan = {x["id"]: key(x) for x in load(a.ml_plan)}
    ml_keys = [key_of_plan[r["id"]] for r in new_man]
    dup = kept_keys & set(ml_keys)
    if dup or len(set(ml_keys)) != len(ml_keys):
        raise SystemExit(f"question overlap: {len(dup)} ML-part questions also in the kept part, "
                         f"{len(ml_keys) - len(set(ml_keys))} repeated within the ML part")

    man = [dict(r, part="kept_signal") for r in old_man if r["id"] in keep] + \
          [dict(r, part="gated_ml") for r in new_man]
    out = {"manifest.json": man}
    for name in ("original_subset.json", "tool_applied_subset.json"):
        old = [dict(x, part="kept_signal") for x in load(a.old_dataset / name) if x["id"] in keep]
        new = [dict(x, part="gated_ml", gate=gate.get(x["id"])) for d in a.ml_part for x in load(d / name)]
        out[name] = old + new
    ids = [x["id"] for x in out["original_subset.json"]]
    assert ids == [x["id"] for x in out["tool_applied_subset.json"]], "subset order mismatch"
    assert len(set(ids)) == len(ids), "duplicate ids"
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in out.items():
        (a.out / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    info = {
        "kept_from": str(a.old_dataset), "ml_part": [str(d) for d in a.ml_part], "n_total": len(ids),
        "n_kept_signal": len(keep), "n_gated_ml": len(new_man),
        "tools": collections.Counter(r["tool_chain"][0]["tool"] for r in man),
        "gate_methods": collections.Counter((g or {}).get("method") for g in gate.values()),
    }
    (a.out / "build_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
