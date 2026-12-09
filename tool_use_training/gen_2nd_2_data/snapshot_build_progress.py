"""Write manifest.json / original_subset.json / tool_applied_subset.json for the samples a
--workers>1 build_dataset.py run has FINISHED so far (from its .records_parallel.jsonl), without
touching the running build. Same output format as the finished build (build_dataset.write_outputs).

    python snapshot_build_progress.py --build_dir ML_PART --input_json plan/input.json --out SNAPSHOT_DIR
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import write_outputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build_dir", type=Path, required=True)
    ap.add_argument("--input_json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = json.loads(a.input_json.read_text(encoding="utf-8"))
    recs = {}
    prog = a.build_dir / ".records_parallel.jsonl"
    if prog.exists():
        for line in prog.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # line being written
            if r.get("record"):
                recs[r["record"]["id"]] = r["record"]
    records = [recs[i["id"]] for i in items if i["id"] in recs]  # plan order
    a.out.mkdir(parents=True, exist_ok=True)
    write_outputs(records, items, a.out / "manifest.json", a.out / "original_subset.json",
                  a.out / "tool_applied_subset.json")
    print(f"snapshot: {len(records)}/{len(items)} finished samples -> {a.out}")


if __name__ == "__main__":
    main()
