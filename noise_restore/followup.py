"""Follow-up on the noise corruption: does mixing the noisy input back in help? (literature-based)

  blend05     alpha * denoised + (1 - alpha) * noisy, alpha = 0.5: "observation adding" (Iwamoto et al.,
              Interspeech 2022), also the speech branch of Focus-Then-Listen (arXiv 2603.04862).
  audiosep_*  AudioSep extracts the noise by text query and it is subtracted. The query is the TRUE noise
              class (oracle), so this is an upper bound for text-queried removal.

Sets, fixed before running:  A speech questions, 0 dB | B the same questions, -10 dB (same noise clips)
                             C sound + music questions, 0 dB

    python followup.py prep --out DIR        # -10 dB audio, its denoised versions, all blends
    <sep_bench env>/python followup.py audiosep --out DIR    # before `blend`
    python followup.py blend --out DIR
    python followup.py report --out DIR      # after qa.py --conditions $(python followup.py conditions)
"""
import argparse, json, os, random, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR, ALPHA = 16000, 0.5
ML = ["speech_enhance", "human_voice_enhance", "remove_bg_sound"]
SETS = {  # set -> (question types, corruption, tools)
    "A": (("speech",), "noise", ML),
    "B": (("speech",), "noise-10", ML),
    "C": (("sound", "music"), "noise", ["audiosep_noise", "denoise_ss", "remove_bg_sound"]),
}


def ids_of(out, types):
    return [i["id"] for i in json.loads((out / "items.json").read_text(encoding="utf-8")) if i["question_type"] in types]


def prep(out, seed=0):
    sys.path.insert(0, str(HERE))
    import build as B
    import soundfile as sf
    from concurrent.futures import ThreadPoolExecutor
    from tools import heavy_tool_pool

    meta, clips = json.loads((out / "corruption.json").read_text()), B.noise_clips()
    ids = ids_of(out, ("speech",))
    for n, iid in enumerate(ids):
        x, _ = sf.read(out / "clean/none" / f"{iid}.wav", dtype="float32")
        for snr, corr in ((0.0, None), (-10.0, "noise-10")):
            noise, cls, fn = B.draw_noise(x, random.Random(f"{seed}-{iid}"), clips, snr)
            assert (cls, fn) == (meta[iid]["noise_class"], meta[iid]["noise_file"])
            if corr:
                B.write(out / corr / "none" / f"{iid}.wav", x + noise)
            elif n < 5:  # the refactored noise code still reproduces the pilot's files
                y, mix = sf.read(out / "noise/none" / f"{iid}.wav", dtype="float32")[0], x + noise
                g = np.dot(mix, y) / np.dot(mix, mix)
                assert np.abs(g * mix - y).max() < 1e-3, iid
    jobs = [(str(out / "noise-10/none" / f"{i}.wav"), str(out / "noise-10" / v / f"{i}.wav"), B.VARIANTS["noise"][v],
             str(out / "work" / f"b_{v}_{i}")) for v in ML for i in ids if not (out / "noise-10" / v / f"{i}.wav").exists()]
    envs = [str(B.DATA_ROOT / "conda_envs" / e / "bin/python") for e in set(B.ML.values())]
    with heavy_tool_pool.serve(envs), ThreadPoolExecutor(3) as tp:
        errs = [e for e in tp.map(B.apply_chain, jobs) if e]
    print(f"prep: {len(jobs)} tool runs, {len(errs)} errors", *errs[:3], sep="\n")


def audiosep(out):  # runs in the sep_bench env
    import librosa, soundfile as sf, torch
    root = Path(os.environ["DATA_ROOT"]) / "sep_bench/ext/audiosep"
    sys.path.insert(0, str(root)); os.chdir(root)
    from pipeline import build_audiosep
    model = build_audiosep("config/audiosep_base.yaml", "checkpoint/audiosep_base_4M_steps.ckpt", "cuda")
    meta = json.loads((out / "corruption.json").read_text())
    dst = out / "noise/audiosep_noise"; dst.mkdir(exist_ok=True)
    todo = [i for i in ids_of(out, SETS["C"][0]) if not (dst / f"{i}.wav").exists()]
    for iid in todo:
        x = librosa.load(out / "noise/none" / f"{iid}.wav", sr=32000)[0]
        with torch.no_grad():
            c = model.query_encoder.get_query_embed(modality="text", text=[meta[iid]["noise_class"].replace("_", " ")], device="cuda")
            y = model.ss_model({"mixture": torch.from_numpy(x)[None, None].cuda(), "condition": c})["waveform"]
        y = y.reshape(-1).float().cpu().numpy()[: len(x)]
        r = librosa.resample(x[: len(y)] - y, orig_sr=32000, target_sr=SR)
        sf.write(dst / f"{iid}.wav", np.clip(r, -1, 1), SR, subtype="PCM_16")
    print(f"audiosep: {len(todo)} files")


def blend(out):
    sys.path.insert(0, str(HERE))
    import build as B
    import librosa
    n = 0
    for types, corr, tools in SETS.values():
        for v in tools:
            for iid in ids_of(out, types):
                dst = out / corr / f"{v}+blend05" / f"{iid}.wav"
                if dst.exists():
                    continue
                a, b = (librosa.load(out / corr / q / f"{iid}.wav", sr=SR)[0] for q in (v, "none"))
                m = min(len(a), len(b))
                B.write(dst, ALPHA * a[:m] + (1 - ALPHA) * b[:m]); n += 1
    print(f"blend: {n} files")


def conditions():
    return list(dict.fromkeys(f"{c}/{q}" for _, c, ts in SETS.values() for q in ["none", *(x for t in ts for x in (t, f"{t}+blend05"))]))


def report(out):
    qa = {}
    for r in map(json.loads, (out / "qa.jsonl").open(encoding="utf-8")):
        qa.setdefault(r["condition"], {})[r["id"]] = r
    from math import comb
    rng, L = np.random.default_rng(0), []
    val = lambda c, ids, k="correct": np.array([qa[c][i][k] for i in ids], float)
    ci = lambda d: np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
    for name, (types, corr, tools) in SETS.items():
        ids = ids_of(out, types); base = f"{corr}/none"
        L += [f"### {name}: {' + '.join(types)}, {'-10' if corr == 'noise-10' else '0'} dB (n={len(ids)})", "",
              f"clean {val('clean/none', ids).mean():.1%}, silence {val('silence/none', ids).mean():.1%}, "
              f"noisy (no tool) {val(base, ids).mean():.1%}", "",
              "| tool | accuracy | vs no tool | F->T / T->F | McNemar p | change in p(correct) [95% CI] |", "|---|---|---|---|---|---|"]
        for v in [x for t in tools for x in (t, f"{t}+blend05")]:
            c = f"{corr}/{v}"; d = val(c, ids) - val(base, ids); dp = val(c, ids, "p_correct") - val(base, ids, "p_correct")
            u, w = int((d > 0).sum()), int((d < 0).sum()); n = u + w
            p = min(1, 2 * sum(comb(n, k) for k in range(min(u, w) + 1)) / 2 ** n) if n else 1
            lo, hi = ci(dp)
            L.append(f"| {v} | {val(c, ids).mean():.1%} | {d.mean():+.1%} | {u} / {w} | {p:.3f} | {dp.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        dp = np.mean([val(f"{corr}/{t}+blend05", ids, "p_correct") - val(f"{corr}/{t}", ids, "p_correct") for t in tools], 0)
        da = np.mean([val(f"{corr}/{t}+blend05", ids) - val(f"{corr}/{t}", ids) for t in tools], 0)
        L += ["", f"blend05 minus the same tool alone, averaged over the {len(tools)} tools: accuracy {da.mean():+.1%} "
              f"[{ci(da)[0]:+.1%}, {ci(da)[1]:+.1%}], p(correct) {dp.mean():+.3f} [{ci(dp)[0]:+.3f}, {ci(dp)[1]:+.3f}]", ""]
    (out / "followup.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prep", "audiosep", "blend", "conditions", "report"])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    print(*conditions()) if a.step == "conditions" else globals()[a.step](a.out)
