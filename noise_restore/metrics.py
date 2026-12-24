"""How close is each corrupted / restored clip to the clean one?  -> metrics.csv

mel_db   mean |difference| of 128-band log-mel spectrograms (25/10 ms, the encoder's front end), each
         relative to its own maximum and floored 80 dB below it; frame by frame without alignment,
         the shorter one padded with silence. 0 = identical.
si_sdr   scale-invariant SDR (dB) after removing a constant lag (<= 0.5 s). Not meaningful after
         time stretching (phase is not preserved).
mel_aligned  mel_db after removing that lag if this makes it smaller (a 40 ms offset is inaudible to a
         question-answering model but costs several dB in mel_db).
lag_ms   that lag; dur_err_s = duration - clean duration.
"""
import argparse, csv, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SR = 16000


def logmel(x):
    import librosa
    m = librosa.feature.melspectrogram(y=x, sr=SR, n_fft=400, hop_length=160, n_mels=128)
    d = 10 * np.log10(np.maximum(m, 1e-10))
    return np.maximum(d, d.max() - 80) - d.max()


def mel_distance(c, y):
    a, b = logmel(c), logmel(y)
    n = max(a.shape[1], b.shape[1])
    a, b = (np.pad(m, ((0, 0), (0, n - m.shape[1])), constant_values=-80) for m in (a, b))
    return float(np.abs(a - b).mean())


def score(job):
    import librosa
    from scipy.signal import correlate
    corr, var, iid, clean, path = job
    c, y = librosa.load(clean, sr=SR)[0], librosa.load(path, sr=SR)[0]
    mel = mel_distance(c, y)
    L = max(len(c), len(y))
    cp, yp = np.pad(c, (0, L - len(c))), np.pad(y, (0, L - len(y)))
    xc = correlate(yp, cp, mode="full", method="fft")
    k = SR // 2
    lag = int(np.argmax(np.abs(xc[L - 1 - k: L + k]))) - k
    yy = np.roll(yp, -lag)
    s = np.dot(yy, cp) / (np.dot(cp, cp) + 1e-9) * cp
    sdr = 10 * np.log10((np.dot(s, s) + 1e-9) / (np.dot(yy - s, yy - s) + 1e-9))
    shifted = y[lag:] if lag >= 0 else np.concatenate([np.zeros(-lag, "f"), y])
    aligned = min(mel, mel_distance(c, shifted)) if lag else mel
    return [corr, var, iid, round(mel, 4), round(aligned, 4), round(float(sdr), 3),
            round(lag / SR * 1000, 2), round((len(y) - len(c)) / SR, 4)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    ids = [i["id"] for i in json.loads((out / "items.json").read_text())]
    jobs = [(d.parent.name, d.name, i, str(out / "clean/none" / f"{i}.wav"), str(d / f"{i}.wav"))
            for d in sorted(out.glob("*/*")) if d.is_dir() and d.parent.name not in ("clean", "silence", "work")
            for i in ids if (d / f"{i}.wav").exists()]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(score, jobs, chunksize=16))
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["corruption", "variant", "id", "mel_db", "mel_aligned", "si_sdr", "lag_ms", "dur_err_s"]); w.writerows(rows)
    print(f"{len(rows)} rows")
    g = {}
    for r in rows:
        g.setdefault((r[0], r[1]), []).append(r[3:])
    for (c, v), m in sorted(g.items()):
        m = np.array(m); base = np.array(g[(c, "none")])
        med = np.median(m, 0)
        print(f"{c:13s} {v:20s} n={len(m)} mel_db={med[0]:6.2f} (corrupted {np.median(base[:,0]):5.2f}) "
              f"aligned={med[1]:6.2f} si_sdr={med[2]:7.2f} lag_ms={med[3]:7.2f} dur_err={med[4]:6.3f}")
