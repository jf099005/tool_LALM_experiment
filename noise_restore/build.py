"""Pick a small MMAU test-mini + MMAR subset, corrupt it, and run the restoring tools.

    python build.py select   --out DIR --n 100     # items.json + clean/ (n questions per benchmark)
    python build.py corrupt  --out DIR             # <corruption>/none/<id>.wav, corruption.json
    python build.py restore  --out DIR [--only SUBSTR ...]   # <corruption>/<tool variant>/<id>.wav

Everything is 16 kHz mono (what the LALM's audio encoder hears), so "restored" means restored for
the model. Every step skips files that exist, so it can be re-run after an interruption.
EVALUATION ONLY: MMAU / MMAR must not be used for training.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "uq")]
SR = 16000
DATA_ROOT = Path(os.environ["DATA_ROOT"])

# Questions whose answer a corruption (tempo, pitch, length, timestamps, loudness) could change.
SENSITIVE = re.compile(
    r"tempo|bpm|beats? per|speed|\bpace\b|\bfast|\bslow|duration|how long|\bseconds?\b|\bminutes?\b|timestamp|"
    r"\d:\d\d|\bpitch|\bkey\b|\bchords?\b|\bscale\b|\bnotes?\b|\bfrequenc|\bhz\b|octave|interval|semitone|"
    r"loud|volume|\bquiet|silen|pause|noise|noisy|recording quality|time signature|\bmeter\b|rhythm", re.I)
# ESC-50 classes that are continuous ambience rather than single events.
NOISE_CLASSES = ["rain", "sea_waves", "wind", "vacuum_cleaner", "engine", "washing_machine", "train", "airplane"]

# corruption -> {variant: tool chain}; {begin}/{end} = the known original segment (oracle parameters).
ML = {"human_voice_enhance": "deepfilternet", "speech_enhance": "extra_tools", "remove_target": "sep_hybrid"}
VARIANTS = {
    "noise": {
        "denoise_ss": [("denoise", {"algorithm": "spectral_subtraction"})],
        "denoise_wiener": [("denoise", {"algorithm": "wiener"})],
        "denoise_adaptive": [("denoise", {"algorithm": "adaptive"})],
        "human_voice_enhance": [("human_voice_enhance", {})],
        "speech_enhance": [("speech_enhance", {})],
        "remove_bg_sound": [("remove_target", {"target_description": "background sound"})],
    },
    "pad": {
        "clipping": [("clipping", {"audio_begin": "{begin}", "audio_end": "{end}"})],
        "trim_40": [("trim_silence", {"threshold_db": 40})],
        "trim_60": [("trim_silence", {"threshold_db": 60})],
    },
    "stretch_x2": {"time_stretch": [("time_stretch", {"rate": 0.5})],
                   "time_stretch_hq": [("time_stretch_hq", {"rate": 0.5})]},
    "stretch_x0.5": {"time_stretch": [("time_stretch", {"rate": 2.0})],
                     "time_stretch_hq": [("time_stretch_hq", {"rate": 2.0})]},
    "speed_x2": {"time_stretch": [("time_stretch", {"rate": 0.5})],
                 "stretch+pitch": [("time_stretch", {"rate": 0.5}), ("pitch_shift", {"n_steps": -12})],
                 "change_speed": [("change_speed", {"rate": 0.5})]},
}
# Control: a tool that does not match the corruption (is any gain specific to restoring?).
for _c in ("pad", "stretch_x2", "stretch_x0.5", "speed_x2"):
    VARIANTS[_c]["mismatch_denoise"] = [("denoise", {"algorithm": "wiener"})]


def write(path: Path, x: np.ndarray) -> None:
    """PCM16, scaled down only if it would clip; atomic, so a killed run leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = np.abs(x).max() if len(x) else 0
    tmp = path.with_name(path.stem + ".tmp.wav")
    sf.write(tmp, x / peak * 0.99 if peak > 0.99 else x, SR, subtype="PCM_16")
    tmp.replace(path)


def select(out: Path, n: int, seed: int) -> None:
    import librosa
    from build_benchmark_tool_input import LETTERS, mmar_items, mmau_items

    items, stats = [], {}
    for bench, gen in (("mmau", mmau_items), ("mmar", mmar_items)):
        pool, dropped = [], collections.Counter()
        for it in gen(DATA_ROOT / "datasets" / bench.upper()):
            choices = [str(c).strip() for c in it["choices"]]
            if not Path(it["audio"]).exists():
                dropped["missing_audio"] += 1
            elif str(it["answer"]).strip() not in choices or len(set(choices)) != len(choices):
                dropped["bad_choices"] += 1
            elif SENSITIVE.search(" ".join([it["question"], *choices])):
                dropped["answer_sensitive"] += 1
            elif not 2 <= sf.info(it["audio"]).duration <= 30.5:
                dropped["duration"] += 1
            else:
                it["choices"] = choices
                pool.append(it)
        # Same number per question type as far as the pool allows (mix-* pooled into "mix").
        groups = collections.defaultdict(list)
        for it in pool:
            groups[it["question_type"].split("-")[0]].append(it)
        rng = random.Random(f"{seed}-{bench}")
        for g in groups.values():
            rng.shuffle(g)
        picked = []
        while len(picked) < min(n, len(pool)):
            for g in sorted(groups):
                if groups[g] and len(picked) < n:
                    picked.append(groups[g].pop())
        stats[bench] = {"pool": len(pool), "dropped": dropped, "picked": len(picked)}
        for it in picked:
            iid = f"{bench}_" + re.sub(r"[^A-Za-z0-9._-]+", "_", str(it["raw_id"]))[:100]
            wav = out / "clean" / "none" / f"{iid}.wav"
            write(wav, librosa.load(it["audio"], sr=SR, mono=True)[0])
            lettered = [f"{LETTERS[i]}. {c}" for i, c in enumerate(it["choices"])]
            items.append({"id": iid, "benchmark": bench, "question": it["question"], "choice": lettered,
                          "answer": lettered[it["choices"].index(str(it["answer"]).strip())],
                          "question_type": it["question_type"], "category": it["category"],
                          "sub_category": it["sub_category"]})
    (out / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "select_stats.json").write_text(json.dumps({"seed": seed, **stats}, indent=1), encoding="utf-8")
    print(json.dumps(stats), collections.Counter((i["benchmark"], i["question_type"]) for i in items))


ESC50 = DATA_ROOT / "sep_bench" / "raw" / "esc50" / "ESC-50-master"


def noise_clips() -> dict:
    import csv
    clips = collections.defaultdict(list)
    for r in csv.DictReader((ESC50 / "meta" / "esc50.csv").open()):
        if r["category"] in NOISE_CLASSES:
            clips[r["category"]].append(r["filename"])
    return clips


def draw_noise(x: np.ndarray, rng: random.Random, clips: dict, snr_db: float):
    """(noise scaled to snr_db against x, class, file); the same rng state gives the same noise."""
    import librosa

    cls = rng.choice(sorted(clips))
    fn = rng.choice(sorted(clips[cls]))
    nz = librosa.load(ESC50 / "audio" / fn, sr=SR, mono=True)[0]
    # ESC-50 zero-pads short clips; drop that, then loop with 0.25 s crossfades.
    nz = librosa.effects.trim(nz, top_db=50)[0]
    fade = min(SR // 4, len(nz) // 3)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    noise = nz.copy()
    while len(noise) < len(x):
        noise = np.concatenate([noise[:-fade], noise[-fade:] * (1 - ramp) + nz[:fade] * ramp, nz[fade:]])
    noise = noise[: len(x)]
    gain = np.sqrt(np.mean(x ** 2) / (np.mean(noise ** 2) + 1e-12) / 10 ** (snr_db / 10))
    return gain * noise, cls, fn


def corrupt(out: Path, seed: int, snr_db: float) -> None:
    from tools.pitch_time import TimeStretchTool
    from tools.restore_tools import ChangeSpeedTool

    clips = noise_clips()
    meta = {}
    for it in json.loads((out / "items.json").read_text(encoding="utf-8")):
        iid = it["id"]
        clean = out / "clean" / "none" / f"{iid}.wav"
        x, _ = sf.read(clean, dtype="float32")
        rng = random.Random(f"{seed}-{iid}")
        noise, cls, fn = draw_noise(x, rng, clips, snr_db)
        lead, trail = rng.uniform(2, 8), rng.uniform(2, 8)
        nl, nt = int(lead * SR), int(trail * SR)
        meta[iid] = {"noise_class": cls, "noise_file": fn, "snr_db": snr_db, "lead_s": nl / SR,
                     "trail_s": nt / SR, "duration_s": len(x) / SR}
        p = lambda c: out / c / "none" / f"{iid}.wav"
        if not p("noise").exists():
            write(p("noise"), x + noise)
        if not p("pad").exists():
            write(p("pad"), np.concatenate([np.zeros(nl, "f"), x, np.zeros(nt, "f")]))
        if not p("silence").exists():
            write(p("silence"), np.zeros_like(x))
        for name, tool, rate in (("stretch_x2", TimeStretchTool, 2.0), ("stretch_x0.5", TimeStretchTool, 0.5),
                                 ("speed_x2", ChangeSpeedTool, 2.0)):
            if not p(name).exists():
                p(name).parent.mkdir(parents=True, exist_ok=True)
                tool.execute({"audio_path": str(clean), "rate": rate}, str(p(name)))
    (out / "corruption.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def apply_chain(job):
    """One (input, chain) -> output wav. Returns an error string or None."""
    src, dst, chain, work = job
    from tools import TOOL_NAME_TO_CLASS, heavy_tool_pool
    from tools.audio_utils import finalize_output, get_duration_seconds, format_timestamp

    try:
        Path(work).mkdir(parents=True, exist_ok=True)
        cur = src
        for k, (tool, params) in enumerate(chain):
            cls, tmp = TOOL_NAME_TO_CLASS[tool], str(Path(work) / f"s{k}.wav")
            params = {"audio_path": cur, **params}
            if tool == "trim_silence":
                params.update(audio_begin=format_timestamp(0), audio_end=format_timestamp(get_duration_seconds(Path(cur))))
            if tool in ML:
                if tool != "remove_target":
                    params["output_path"] = tmp
                else:  # writes next to its input: give it a private copy
                    params["audio_path"] = str(Path(work) / "in.wav")
                    Path(params["audio_path"]).write_bytes(Path(cur).read_bytes())
                res = heavy_tool_pool.run_tool(tool, str(DATA_ROOT / "conda_envs" / ML[tool] / "bin" / "python"), params)
            elif cls.requires_output_path():
                res = cls.execute(params, tmp)
            else:
                res = cls.execute(params)
            cur = res.get("output_path") or res["clip_path"]
        finalize_output(Path(cur), Path(dst))
        return None
    except Exception as exc:  # noqa: BLE001 - counted and reported by the caller
        return f"{dst}: {type(exc).__name__}: {exc}"
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


def restore(out: Path, only) -> None:
    from tools import heavy_tool_pool
    from tools.audio_utils import format_timestamp

    meta = json.loads((out / "corruption.json").read_text(encoding="utf-8"))
    cpu, gpu = [], []
    for corr, variants in VARIANTS.items():
        for var, chain in variants.items():
            if only and not any(s in f"{corr}/{var}" for s in only):
                continue
            for iid, m in meta.items():
                dst = out / corr / var / f"{iid}.wav"
                if dst.exists():
                    continue
                span = {"{begin}": format_timestamp(m["lead_s"] + 1e-5), "{end}": format_timestamp(m["lead_s"] + m["duration_s"])}
                ch = [(t, {k: span.get(v, v) if isinstance(v, str) else v for k, v in p.items()}) for t, p in chain]
                job = (str(out / corr / "none" / f"{iid}.wav"), str(dst), ch, str(out / "work" / f"{corr}_{var}_{iid}"))
                (gpu if any(t in ML for t, _ in chain) else cpu).append(job)
    print(f"cpu jobs {len(cpu)}, ML jobs {len(gpu)}", flush=True)
    errors = []
    envs = sorted({str(DATA_ROOT / "conda_envs" / ML[t] / "bin" / "python") for j in gpu for t, _ in j[2] if t in ML})
    with heavy_tool_pool.serve(envs), ProcessPoolExecutor(6) as pp, ThreadPoolExecutor(3) as tp:
        for i, err in enumerate(e for r in (tp.map(apply_chain, gpu), pp.map(apply_chain, cpu, chunksize=4)) for e in r):
            if err:
                errors.append(err)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(cpu) + len(gpu)} ({len(errors)} errors)", flush=True)
    (out / "restore_errors.json").write_text(json.dumps(errors, indent=1), encoding="utf-8")
    print(f"restore done, {len(errors)} errors", *errors[:5], sep="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["select", "corrupt", "restore"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100, help="questions per benchmark")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snr", type=float, default=0.0, help="noise corruption SNR (dB)")
    ap.add_argument("--only", nargs="*", help="restore: only corruption/variant names containing one of these")
    a = ap.parse_args()
    if a.step == "select":
        select(a.out, a.n, a.seed)
    elif a.step == "corrupt":
        corrupt(a.out, a.seed, a.snr)
    else:
        restore(a.out, a.only)
