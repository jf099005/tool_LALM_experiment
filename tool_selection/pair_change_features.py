"""How much did the tool change the audio? Length-invariant distances between each original clip and
its tool-applied version (both resampled to 16 kHz mono, the model's input rate). Cheap: needs no
model, only the tool output -- so it can screen generated variants before running UQ on them.

    python tool_selection/pair_change_features.py --manifest manifest.json --out pair_change.pkl --workers 14
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np  # noqa: E402

SR, N_FFT, HOP, N_MELS = 16000, 1024, 320, 64
EPS = 1e-10


def describe(y):
    import librosa

    P = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    mel = librosa.feature.melspectrogram(S=P, sr=SR, n_mels=N_MELS)
    logmel = 10 * np.log10(mel + EPS)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=20)
    rms = np.sqrt(np.mean(y ** 2) + EPS)
    return {"logmel_mean": logmel.mean(1), "logmel_std": logmel.std(1), "mfcc_mean": mfcc.mean(1),
            "mfcc_std": mfcc.std(1), "rms_db": 20 * np.log10(rms), "dur": len(y) / SR,
            "logmel": logmel, "frame_db": 10 * np.log10(P.sum(0) + EPS)}


def pair(item):
    import librosa

    out = {"id": item["id"]}
    try:
        a, _ = librosa.load(item["original_audio"], sr=SR, mono=True)
        b, _ = librosa.load(item["tool_applied_audio"], sr=SR, mono=True)
        A, B = describe(a), describe(b)
        # level-normalised spectral shape (removes pure gain changes) vs raw level
        sa = A["logmel_mean"] - A["logmel_mean"].mean(); sb = B["logmel_mean"] - B["logmel_mean"].mean()
        out["d_logmel_mean"] = float(np.sqrt(np.mean((A["logmel_mean"] - B["logmel_mean"]) ** 2)))
        out["d_spec_shape"] = float(np.sqrt(np.mean((sa - sb) ** 2)))
        out["d_logmel_std"] = float(np.sqrt(np.mean((A["logmel_std"] - B["logmel_std"]) ** 2)))
        out["d_mfcc_mean"] = float(np.linalg.norm(A["mfcc_mean"][1:] - B["mfcc_mean"][1:]))  # excl. c0 (level)
        out["d_mfcc_std"] = float(np.linalg.norm(A["mfcc_std"] - B["mfcc_std"]))
        out["d_rms_db"] = float(B["rms_db"] - A["rms_db"])
        out["dur_ratio"] = float(B["dur"] / max(A["dur"], EPS))
        # frame-aligned distance when lengths match (gain/filter tools); NaN otherwise
        if abs(A["logmel"].shape[1] - B["logmel"].shape[1]) <= 2:
            n = min(A["logmel"].shape[1], B["logmel"].shape[1])
            la, lb = A["logmel"][:, :n], B["logmel"][:, :n]
            la = la - la.mean(); lb = lb - lb.mean()
            out["d_aligned_logmel"] = float(np.sqrt(np.mean((la - lb) ** 2)))
            fa, fb = A["frame_db"][:n], B["frame_db"][:n]
            out["corr_envelope"] = float(np.corrcoef(fa, fb)[0, 1]) if fa.std() > 0 and fb.std() > 0 else 1.0
        else:
            out["d_aligned_logmel"] = np.nan
            out["corr_envelope"] = np.nan
        out["identical"] = int(len(a) == len(b) and np.allclose(a, b, atol=1e-4))
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def main():
    import multiprocessing as mp

    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="manifest.json with original_audio / tool_applied_audio per id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    items = json.load(open(a.manifest, encoding="utf-8"))
    if a.limit:
        items = items[: a.limit]
    t0, rows = time.time(), []
    with mp.Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(pair, items, chunksize=8), 1):
            rows.append(r)
            if k % 4000 == 0 or k == len(items):
                el = time.time() - t0
                print(f"{k}/{len(items)}  {el / 60:.1f} min  ETA {(len(items) - k) * el / k / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows).set_index("id")
    df.to_pickle(a.out)
    print(f"wrote {a.out}: {df.shape}, errors {int(df['error'].notna().sum()) if 'error' in df else 0}")


if __name__ == "__main__":
    main()
