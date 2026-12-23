"""Audio loading and resumable result files for the UQ benchmark: finished items are appended to
`<output>.partial.jsonl` after every batch and merged into `<output>` when the run completes."""
from __future__ import annotations

import json
import os
from typing import List

import librosa
import numpy as np


def load_audio(path: str, sr: int = 16000):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32), sr

def load_subset(subset_path: str) -> List[dict]:
    with open(subset_path, "r", encoding="utf-8") as f:
        subset = json.load(f)
    if not isinstance(subset, list):
        raise ValueError("Subset file must contain a JSON list.")
    return subset


def save_results_atomic(results: List[dict], output_path: str) -> None:
    """Write to a temp file then rename, so an interrupt (Ctrl+C, OOM kill,
    power loss) never leaves a half-written, unparsable results file."""
    tmp_path = f"{output_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, output_path)


def partial_path(output_path: str) -> str:
    return f"{output_path}.partial.jsonl"


def append_partial(entries: List[dict], output_path: str) -> None:
    """Progress log: one JSON line per finished item, appended after every batch.
    Cheap at any dataset size (unlike rewriting the full JSON each time); merged
    into `output_path` when the run completes."""
    with open(partial_path(output_path), "a", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_previous_results(output_path: str) -> List[dict]:
    """Finished results from `output_path` (a completed or older run) plus the
    progress log of an interrupted run. A line cut off by a crash is ignored."""
    results: List[dict] = []
    if os.path.exists(output_path):
        try:
            with open(output_path, encoding="utf-8") as f:
                data = json.load(f)
            results = data if isinstance(data, list) else []
        except json.JSONDecodeError:
            backup = f"{output_path}.corrupt"
            os.replace(output_path, backup)
            print(f"Warning: {output_path} was unreadable; moved to {backup}.")
    seen = {r.get("id") for r in results}
    partial = partial_path(output_path)
    if os.path.exists(partial):
        with open(partial, encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("id") not in seen:
                    seen.add(entry.get("id"))
                    results.append(entry)
    return results
