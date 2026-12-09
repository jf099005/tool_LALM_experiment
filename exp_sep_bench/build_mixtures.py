"""Build synthetic mixtures with reference stems for comparing extract/remove_target backends.

Scenarios (all 7 s, mono, 44.1 kHz; stems scaled together so that mix == sum(stems)):
  cass   speech (LibriSpeech test-clean) + background music (MUSDB18 7 s test accompaniment,
         i.e. drums+bass+other, no vocals) + background sound (2 ESC-50 events, human-voice
         classes excluded). Music -6..-15 dB, events -3..-12 dB relative to speech RMS.
  noise  speech + noise (stationary ESC-50 classes, or white/pink/brown noise) at SNR -5..10 dB.
  music  MUSDB18 7 s test mixture: vocals + accompaniment (tracks with near-silent vocals dropped).

Output: <out>/<scenario>/<id>/{mix,speech,music,sfx,noise,vocals,accompaniment}.wav + items.jsonl
Each item lists the evaluated labels with the stems whose sum is that label's target.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa

SR = 44100
DUR = 7.0
N = int(SR * DUR)

NOISE_CLASSES = {"rain", "wind", "sea_waves", "crackling_fire", "vacuum_cleaner", "engine",
                 "airplane", "train", "washing_machine", "helicopter"}
HUMAN_CLASSES = {"crying_baby", "sneezing", "clapping", "breathing", "coughing", "footsteps",
                 "laughing", "brushing_teeth", "snoring", "drinking_sipping"}

LABELS = {
    "cass": {"vocals": ["speech"], "background music": ["music"], "background sound": ["sfx"]},
    "noise": {"vocals": ["speech"], "noise": ["noise"]},
    "music": {"vocals": ["vocals"], "background music": ["accompaniment"]},
}


def rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def load(path, sr=SR):
    x, _ = librosa.load(str(path), sr=sr, mono=True)
    return x.astype(np.float32)


def fit(x, n=N):
    """Tile (with short crossfade) or crop to n samples."""
    if len(x) >= n:
        return x[:n]
    out = x
    fade = min(2048, len(x) // 4)
    while len(out) < n:
        w = np.linspace(0, 1, fade, dtype=np.float32)
        out = np.concatenate([out[:-fade], out[-fade:] * (1 - w) + x[:fade] * w, x[fade:]])
    return out[:n]


def colored_noise(kind, rng):
    white = rng.standard_normal(N).astype(np.float32)
    if kind == "white":
        return white
    spec = np.fft.rfft(white)
    f = np.arange(len(spec)) + 1.0
    spec = spec / (np.sqrt(f) if kind == "pink" else f)
    return np.fft.irfft(spec, n=N).astype(np.float32)


def speech_clip(utts, rng):
    spk = rng.choice(sorted(utts))
    files = list(utts[spk])
    rng.shuffle(files)
    parts, total = [], 0
    for f in files:
        x = load(f)
        x, _ = librosa.effects.trim(x, top_db=35)
        parts.append(x)
        parts.append(np.zeros(int(0.25 * SR), np.float32))
        total += len(x)
        if total > N:
            break
    s = np.concatenate(parts)
    start = rng.randint(0, max(0, len(s) - N))
    return fit(s[start:])


def place_events(files, rng, k=2):
    out = np.zeros(N, np.float32)
    for f in rng.sample(files, k):
        x, _ = librosa.effects.trim(load(f), top_db=40)
        x = x[: int(4 * SR)]
        start = rng.randint(0, N - len(x))
        out[start:start + len(x)] += x / (rms(x) + 1e-6)
    return out


def save_item(d: Path, stems: dict):
    mix = sum(stems.values())
    scale = 0.9 / max(1e-6, float(np.abs(mix).max()))
    d.mkdir(parents=True, exist_ok=True)
    sf.write(d / "mix.wav", mix * scale, SR, subtype="FLOAT")
    for k, v in stems.items():
        sf.write(d / f"{k}.wav", v * scale, SR, subtype="FLOAT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--librispeech", required=True, help="LibriSpeech/test-clean dir")
    ap.add_argument("--esc50", required=True, help="ESC-50-master dir")
    ap.add_argument("--musdb", required=True, help="musdb 7s root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)
    out = Path(a.out)

    utts = {}
    for f in sorted(Path(a.librispeech).rglob("*.flac")):
        utts.setdefault(f.parts[-3], []).append(f)

    import csv
    noise_files, sfx_files = [], []
    with open(Path(a.esc50) / "meta" / "esc50.csv") as fh:
        for r in csv.DictReader(fh):
            p = Path(a.esc50) / "audio" / r["filename"]
            if r["category"] in NOISE_CLASSES:
                noise_files.append(p)
            elif r["category"] not in HUMAN_CLASSES:
                sfx_files.append(p)

    import musdb
    db = musdb.DB(root=a.musdb, subsets="test")
    tracks = []
    for t in db:
        voc = t.targets["vocals"].audio.mean(1).astype(np.float32)
        acc = t.targets["accompaniment"].audio.mean(1).astype(np.float32)
        voc = librosa.resample(voc, orig_sr=t.rate, target_sr=SR) if t.rate != SR else voc
        acc = librosa.resample(acc, orig_sr=t.rate, target_sr=SR) if t.rate != SR else acc
        tracks.append((t.name, fit(voc), fit(acc)))

    rows = []
    # cass
    for i in range(a.n):
        sp = speech_clip(utts, rng)
        _, _, acc = tracks[i % len(tracks)]
        sp /= rms(sp)
        mu = acc / rms(acc) * 10 ** (-rng.uniform(6, 15) / 20)
        ev = place_events(sfx_files, rng)
        ev = ev / rms(ev) * 10 ** (-rng.uniform(3, 12) / 20)
        iid = f"cass_{i:03d}"
        save_item(out / "cass" / iid, {"speech": sp, "music": mu, "sfx": ev})
        rows.append({"id": iid, "scenario": "cass", "dir": f"cass/{iid}", "labels": LABELS["cass"]})
    # noise
    for i in range(a.n):
        sp = speech_clip(utts, rng)
        sp /= rms(sp)
        if rng.random() < 0.3:
            nz = colored_noise(rng.choice(["white", "pink", "brown"]), nrng)
        else:
            nz = fit(load(rng.choice(noise_files)))
        snr = rng.uniform(-5, 10)
        nz = nz / rms(nz) * 10 ** (-snr / 20)
        iid = f"noise_{i:03d}"
        save_item(out / "noise" / iid, {"speech": sp, "noise": nz})
        rows.append({"id": iid, "scenario": "noise", "dir": f"noise/{iid}", "labels": LABELS["noise"],
                     "snr": snr})
    # music
    k = 0
    for name, voc, acc in tracks:
        if rms(voc) < 0.1 * rms(acc):
            continue
        iid = f"music_{k:03d}"
        save_item(out / "music" / iid, {"vocals": voc, "accompaniment": acc})
        rows.append({"id": iid, "scenario": "music", "dir": f"music/{iid}", "labels": LABELS["music"],
                     "track": name})
        k += 1
        if k >= a.n:
            break

    with open(out / "items.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} items to {out}")


if __name__ == "__main__":
    main()
