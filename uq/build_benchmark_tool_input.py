"""MMAU test-mini / MMAR -> an input json for gen_2nd_2_data/build_dataset.py with K tool copies per
question, so the UQ benchmark (qwen3_uq_benchmark.py) can compare original vs tool-applied audio on
the public benchmarks.

Each question becomes K items `<base_id>__t<k>` (`base_id` = the question), each with one forced
tool (`force_tools`), drawn per question as K *distinct* tools with build_dataset.draw_tool_names
from the tool config (same weights / 40% ML share as the 50k AudioMCQ set; no LLM gate). Tool
parameters are drawn later by build_dataset.py itself. qwen3_uq_benchmark.py scores the original
side once per base_id (--dedupe_original).

Choices are lettered "A. ..." in the benchmark's order (no shuffle) and the answer is the full
lettered option, as in the AudioMCQ uq_subset.json. Like stage3_mcq_rl/build_mcq_dataset.py the
benchmark keeps its full denominator: duplicated options are de-duplicated and an answer that is
not verbatim among the options is mapped to the closest one (ratio >= 0.6); both are flagged in
`repaired`. Items whose answer still can't be mapped are dropped and counted.

    python build_benchmark_tool_input.py --benchmark mmau --k 3 --out $DATA_ROOT/datasets/mmau_test_mini_k3/input.json
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import random
import re
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GD = REPO / "tool_use_training" / "gen_2nd_2_data"
sys.path.insert(0, str(GD))
sys.path.insert(0, str(REPO))

LETTERS = "ABCDEFGHIJ"


def mmau_items(root: Path):
    audio_dir = root / "test-mini-audios"
    audio_dir.mkdir(exist_ok=True)
    if len(list(audio_dir.glob("*.wav"))) < 1000:
        import pyarrow.parquet as pq

        # The HF parquet's audio struct has no usable path; other_attributes.id is the json id.
        table = pq.read_table(root / "test_mini.parquet", columns=["context", "other_attributes"])
        for ctx, attrs in zip(table.column("context").to_pylist(), table.column("other_attributes").to_pylist()):
            out = audio_dir / f"{json.loads(attrs)['id']}.wav"
            if not out.exists():
                out.write_bytes(ctx["bytes"])
    for row in json.loads((root / "mmau-test-mini.json").read_text(encoding="utf-8")):
        yield {"raw_id": row["id"], "audio": audio_dir / Path(row["audio_id"]).name,
               "question": row["question"], "choices": row["choices"], "answer": row["answer"],
               "question_type": row.get("task"), "category": row.get("category"),
               "sub_category": row.get("sub-category"), "difficulty": row.get("difficulty")}


def mmar_items(root: Path):
    if not (root / "audio").is_dir():
        with tarfile.open(root / "mmar-audio.tar.gz") as tar:
            tar.extractall(root, filter="data")
    for row in json.loads((root / "MMAR-meta.json").read_text(encoding="utf-8")):
        yield {"raw_id": row["id"], "audio": (root / row["audio_path"]).resolve(),
               "question": row["question"], "choices": row["choices"], "answer": row["answer"],
               "question_type": row.get("modality"), "category": row.get("category"),
               "sub_category": row.get("sub-category")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=["mmau", "mmar"], required=True)
    ap.add_argument("--root", type=Path, help="benchmark dir (default $DATA_ROOT/datasets/MMAU or MMAR)")
    ap.add_argument("--k", type=int, default=1, help="distinct tools (= tool-applied copies) per question")
    ap.add_argument("--tool-config", type=Path, default=GD / "tool_config_local_ml.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import os
    from build_dataset import draw_tool_names
    from tool_appliers import available_tool_names, load_tool_config, tool_weights

    root = args.root or Path(os.environ["DATA_ROOT"]) / "datasets" / args.benchmark.upper()
    cfg = load_tool_config(args.tool_config)
    names = available_tool_names(cfg)  # same list and order build_dataset.py draws from
    weights = tool_weights(cfg, names)
    rng = random.Random(args.seed)

    items, dropped, repaired = [], collections.Counter(), collections.Counter()
    for it in (mmau_items(root) if args.benchmark == "mmau" else mmar_items(root)):
        if not Path(it["audio"]).exists():
            dropped["missing_audio"] += 1
            continue
        choices = [str(c).strip() for c in it["choices"]]
        answer, fix = str(it["answer"]).strip(), ""
        if len(set(choices)) != len(choices):
            choices, fix = list(dict.fromkeys(choices)), "dedup_choices"
        if answer not in choices:
            best = max(choices, key=lambda c: difflib.SequenceMatcher(None, c.lower(), answer.lower()).ratio())
            if difflib.SequenceMatcher(None, best.lower(), answer.lower()).ratio() < 0.6:
                dropped["answer_not_in_choices"] += 1
                continue
            answer, fix = best, "fuzzy_answer"
        if not 2 <= len(choices) <= len(LETTERS):
            dropped["bad_choices"] += 1
            continue
        if fix:
            repaired[fix] += 1
        lettered = [f"{LETTERS[i]}. {c}" for i, c in enumerate(choices)]
        base = f"{args.benchmark}_" + re.sub(r"[^A-Za-z0-9._-]+", "_", str(it["raw_id"])).strip("_")[:100]
        tools = draw_tool_names(names, weights, min(args.k, len(names)), rng, cfg)
        for k, tool in enumerate(tools):
            items.append({
                "id": f"{base}__t{k}", "base_id": base, "source_id": str(it["raw_id"]),
                "data_source": args.benchmark, "question": it["question"], "choice": lettered,
                "answer": lettered[choices.index(answer)], "question_type": it.get("question_type"),
                "category": it.get("category"), "sub_category": it.get("sub_category"),
                "difficulty": it.get("difficulty"), "repaired": fix,
                "audio_path": str(it["audio"]), "audio_url": str(it["audio"]), "force_tools": [tool],
            })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    n_q = len({i["base_id"] for i in items})
    print(json.dumps({"questions": n_q, "items": len(items), "k": args.k, "dropped": dropped,
                      "repaired": repaired, "tools": collections.Counter(i["force_tools"][0] for i in items)},
                     indent=1))


if __name__ == "__main__":
    main()
