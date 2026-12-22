"""Stage a (not self-contained) dataset dir for upload to the cluster.

A dataset dir like audiomcq_strong_50k_tool_applied_ml40_gated_partial holds only jsons; its audio
lives in other build dirs under $DATA_ROOT. This writes:
  - the dataset's jsons (every *.json, recursively -- e.g. ml_only/ too) into --staging, with every
    path under --data_root rewritten to --remote_root, so they work on the cluster as is;
  - --file_list: the audio files the subsets use, relative to --data_root (for rsync --files-from),
    so the cluster ends up with the same layout under --remote_root.

    python prepare_dataset_upload.py --dataset DIR --data_root $DATA_ROOT --remote_root /work/.../LALM_UQ \
        --staging STAGE_DIR --file_list files.txt
"""
import argparse
import json
from pathlib import Path

AUDIO_KEYS = ("audio_path", "audio_url", "original_audio", "tool_applied_audio")


def rewrite(obj, src, dst):
    if isinstance(obj, str):
        return dst + obj[len(src):] if obj.startswith(src) else obj
    if isinstance(obj, list):
        return [rewrite(v, src, dst) for v in obj]
    if isinstance(obj, dict):
        return {k: rewrite(v, src, dst) for k, v in obj.items()}
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--remote_root", required=True)
    ap.add_argument("--staging", type=Path, required=True)
    ap.add_argument("--file_list", type=Path, required=True)
    a = ap.parse_args()
    src, dst = a.data_root.rstrip("/"), a.remote_root.rstrip("/")
    files, missing, outside = set(), [], set()
    n_json = 0
    # Only the dataset's own files: build intermediates in the dir (e.g. plan/input.json, which
    # points at the raw source corpus) are neither needed on the cluster nor worth uploading audio for.
    wanted = {"original_subset.json", "tool_applied_subset.json", "manifest.json", "build_info.json"}
    for jf in sorted(p for p in a.dataset.rglob("*.json") if p.name in wanted):
        data = json.loads(jf.read_text(encoding="utf-8"))
        if isinstance(data, list) and data and isinstance(data[0], dict):
            for rec in data:
                for k in AUDIO_KEYS:
                    p = rec.get(k)
                    if not isinstance(p, str) or not p:
                        continue
                    if not p.startswith(src + "/"):
                        outside.add(p)
                        continue
                    if not Path(p).exists():
                        missing.append(p)
                        continue
                    files.add(p[len(src) + 1:])
        out = a.staging / jf.relative_to(a.dataset)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rewrite(data, src, dst), ensure_ascii=False, indent=1), encoding="utf-8")
        n_json += 1
    if missing:
        raise SystemExit(f"{len(missing)} audio files missing, e.g. {missing[:3]}")
    if outside:
        raise SystemExit(f"{len(outside)} audio paths outside {src}, e.g. {sorted(outside)[:3]}")
    a.file_list.write_text("".join(f + "\n" for f in sorted(files)), encoding="utf-8")
    size = sum((Path(src) / f).stat().st_size for f in files)
    print(f"staged {n_json} json(s); {len(files)} audio files, {size / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
