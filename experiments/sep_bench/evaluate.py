"""Score backend outputs against reference stems (everything resampled to 16 kHz mono,
the rate the LALM consumes).

Per (backend, scenario, label, item), for extract (target) and remove (residual):
  si_sdr     SI-SDR(est, ref) in dB
  si_sdri    SI-SDR improvement over using the mixture itself as the estimate
  mel_snr    10*log10(|M_ref|^2 / |M_est - M_ref|^2) on log-free mel magnitudes (phase-blind;
             fairer to generative models like SAM-Audio whose waveforms are not phase-aligned)
Writes per-item CSV and a summary table (median, with mean in brackets) plus speed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa

SR = 16000


def load(p):
    x, s = sf.read(str(p), dtype="float32", always_2d=True)
    x = x.mean(1)
    return librosa.resample(x, orig_sr=s, target_sr=SR) if s != SR else x


def si_sdr(est, ref):
    n = min(len(est), len(ref))
    est, ref = est[:n] - est[:n].mean(), ref[:n] - ref[:n].mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-9)
    t = a * ref
    return 10 * np.log10((np.dot(t, t) + 1e-9) / (np.dot(est - t, est - t) + 1e-9))


_MEL = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=80)


def mel(x):
    return _MEL @ np.abs(librosa.stft(x, n_fft=1024, hop_length=256))


def mel_snr(est, ref):
    n = min(len(est), len(ref))
    me, mr = mel(est[:n]), mel(ref[:n])
    return 10 * np.log10((np.sum(mr ** 2) + 1e-9) / (np.sum((me - mr) ** 2) + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backends", nargs="+", required=True)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    items = [json.loads(l) for l in open(data / "items.jsonl")]
    rows = []
    for it in items:
        d = data / it["dir"]
        mix = load(d / "mix.wav")
        stems = {p.stem: load(p) for p in d.glob("*.wav") if p.stem != "mix"}
        for lab, parts in it["labels"].items():
            tref = sum(stems[s] for s in parts)
            rref = mix - tref
            base = {"target": si_sdr(mix, tref), "residual": si_sdr(mix, rref)}
            for be in a.backends:
                bd = out / be / it["id"]
                if not (bd / f"{lab}.target.wav").exists():
                    continue
                for kind, ref in (("target", tref), ("residual", rref)):
                    est = load(bd / f"{lab}.{kind}.wav")
                    s = si_sdr(est, ref)
                    rows.append({"backend": be, "scenario": it["scenario"], "label": lab,
                                 "op": "extract" if kind == "target" else "remove", "id": it["id"],
                                 "si_sdr": s, "si_sdri": s - base[kind], "mel_snr": mel_snr(est, ref)})
    import csv
    with open(out / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # summary
    keys = sorted({(r["scenario"], r["label"], r["op"]) for r in rows})
    lines = []
    for metric in ("si_sdri", "mel_snr"):
        lines.append(f"\n## {metric} (median [mean]) over items\n")
        lines.append("| scenario | label | op | " + " | ".join(a.backends) + " |")
        lines.append("|---" * (3 + len(a.backends)) + "|")
        for k in keys:
            cells = []
            for be in a.backends:
                v = [r[metric] for r in rows if (r["scenario"], r["label"], r["op"]) == k and r["backend"] == be]
                cells.append(f"{np.median(v):.1f} [{np.mean(v):.1f}]" if v else "—")
            lines.append(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(cells) + " |")
    lines.append("\n## speed\n\n| backend | load s | sec / item (all labels) | peak GPU GB |\n|---|---|---|---|")
    for be in a.backends:
        tf = out / be / "timing.jsonl"
        if not tf.exists():
            continue
        recs = [json.loads(l) for l in open(tf)]
        secs = [r["sec"] for r in recs if "sec" in r]
        load_s = next((r["load_s"] for r in recs if "load_s" in r), float("nan"))
        peak = next((r["peak_gb"] for r in recs if "peak_gb" in r), float("nan"))
        lines.append(f"| {be} | {load_s:.0f} | {np.median(secs):.2f} | {peak:.1f} |")
    txt = "\n".join(lines)
    (out / "summary.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
