"""Signal features of each ORIGINAL clip, for predicting which tool will help before applying it.

One row per item id: level/dynamics, silence (at each trim_silence threshold), how the energy is
spread over time (for `clipping`, which keeps only [0, fraction*duration]), spectral shape and
effective bandwidth (super_resolution / pre_emphasis / spectral_normalize), noise floor / SNR
estimate (denoise), pitch and rhythm (pitch_shift / time_stretch), and MFCC statistics.

    python tool_selection/extract_audio_features.py --subset original_subset.json --out features.pkl --workers 14
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np  # noqa: E402

N_FFT, HOP = 2048, 512
EPS = 1e-10
TRIM_THRESHOLDS = (20, 25, 30, 35, 40, 45)  # tool_config trim_silence threshold_db values
ENERGY_POINTS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # clipping keeps [0, f*duration], f ~ U(0.4, 0.9)


def db(x):
    return 20 * np.log10(np.maximum(x, EPS))


def features(path):
    import librosa
    import soundfile as sf

    raw, sr = sf.read(path, dtype="float32", always_2d=True)
    f = {"sr": sr, "channels": raw.shape[1]}
    if raw.shape[1] > 1:
        a, b = raw[:, 0], raw[:, 1]
        f["stereo_corr"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 1.0
    else:
        f["stereo_corr"] = 1.0
    y = raw.mean(axis=1)
    n = len(y)
    dur = n / sr
    f["duration"] = dur
    if n < N_FFT or not np.any(y):
        f["empty"] = 1
        return f
    f["empty"] = 0

    # ---- level / dynamics -------------------------------------------------
    peak = float(np.abs(y).max())
    rms = float(np.sqrt(np.mean(y ** 2)))
    f["peak_db"] = db(peak)
    f["rms_db"] = db(rms)
    f["crest_db"] = f["peak_db"] - f["rms_db"]
    f["dc_offset"] = float(abs(y.mean()))
    f["dc_ratio"] = f["dc_offset"] / (rms + EPS)
    f["fullscale_ratio"] = float(np.mean(np.abs(y) >= 0.99))      # samples at digital full scale
    f["nearpeak_ratio"] = float(np.mean(np.abs(y) >= 0.98 * peak))  # flat-topped (clipped) waveform
    frame_rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    fdb = db(frame_rms)
    for p in (5, 10, 50, 90, 95):
        f[f"frame_db_p{p}"] = float(np.percentile(fdb, p))
    f["dyn_range_db"] = f["frame_db_p95"] - f["frame_db_p5"]
    f["snr_est_db"] = f["frame_db_p90"] - f["frame_db_p10"]  # loud frames vs noise floor
    f["frame_db_std"] = float(fdb.std())
    t = librosa.frames_to_time(np.arange(len(fdb)), sr=sr, hop_length=HOP)

    # ---- silence (relative to the loudest frame, as librosa.effects.trim does) ----
    top = fdb.max()
    for th in TRIM_THRESHOLDS:
        loud = fdb > top - th
        idx = np.flatnonzero(loud)
        lead = t[idx[0]] if len(idx) else dur
        trail = dur - t[idx[-1]] - HOP / sr if len(idx) else dur
        f[f"lead_sil_{th}"] = float(max(lead, 0.0))
        f[f"trail_sil_{th}"] = float(max(trail, 0.0))
        f[f"sil_frac_{th}"] = float(1 - loud.mean())
    f["trim_frac_30"] = (f["lead_sil_30"] + f["trail_sil_30"]) / dur

    # ---- energy over time (clipping) -----------------------------------------
    e = frame_rms ** 2
    ce = np.cumsum(e) / (e.sum() + EPS)
    for p in ENERGY_POINTS:
        f[f"energy_first_{int(p * 100)}"] = float(np.interp(p * dur, t, ce))
    f["energy_centroid_t"] = float((t * e).sum() / (e.sum() + EPS) / dur)  # 0 = early, 1 = late

    # ---- spectrum ---------------------------------------------------------
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    P = S ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    ltas = P.mean(axis=1)  # long-term average spectrum
    ltas_db = 10 * np.log10(ltas + EPS)
    for name, val in (("centroid", librosa.feature.spectral_centroid(S=S, sr=sr)[0]),
                      ("bandwidth", librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]),
                      ("rolloff85", librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]),
                      ("rolloff99", librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.99)[0]),
                      ("flatness", librosa.feature.spectral_flatness(S=S)[0]),
                      ("zcr", librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0])):
        f[f"{name}_mean"] = float(val.mean())
        f[f"{name}_std"] = float(val.std())
    f["flatness_db"] = float(10 * np.log10(f["flatness_mean"] + EPS))
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    for i, v in enumerate(contrast.mean(axis=1)):
        f[f"contrast_{i}"] = float(v)
    # effective bandwidth: highest frequency within 50/70 dB of the LTAS peak (bandlimited sources)
    for drop in (50, 70):
        above = np.flatnonzero(ltas_db > ltas_db.max() - drop)
        f[f"eff_bw_{drop}db"] = float(freqs[above[-1]]) if len(above) else 0.0
    band = lambda lo, hi: ltas[(freqs >= lo) & (freqs < hi)].sum()  # noqa: E731
    tot = ltas.sum() + EPS
    f["band_low_lt300"] = float(band(0, 300) / tot)
    f["band_mid_300_3k"] = float(band(300, 3000) / tot)
    f["band_high_3k_8k"] = float(band(3000, 8000) / tot)
    f["band_vhigh_gt8k"] = float(band(8000, sr / 2 + 1) / tot)
    sel = freqs > 50
    f["spectral_tilt"] = float(np.polyfit(np.log10(freqs[sel]), ltas_db[sel], 1)[0])  # dB/decade

    # ---- rhythm / harmonicity / pitch --------------------------------------
    onset_env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S, ref=np.max), sr=sr, hop_length=HOP)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    f["onset_rate"] = len(onsets) / dur
    f["onset_strength_mean"] = float(onset_env.mean())
    f["onset_strength_std"] = float(onset_env.std())
    tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    f["tempo"] = float(np.atleast_1d(tempo)[0])
    ac = librosa.autocorrelate(onset_env - onset_env.mean())
    f["rhythm_periodicity"] = float(ac[2:].max() / (ac[0] + EPS)) if len(ac) > 2 else 0.0
    H, Pc = librosa.decompose.hpss(S)
    f["harmonic_ratio"] = float((H ** 2).sum() / ((H ** 2).sum() + (Pc ** 2).sum() + EPS))
    f0 = librosa.yin(y, fmin=60, fmax=1000, sr=sr, frame_length=N_FFT, hop_length=HOP)
    m = min(len(f0), len(frame_rms))
    f0, fr = f0[:m], frame_rms[:m]
    voiced = (fr > np.median(fr)) & (librosa.feature.spectral_flatness(S=S)[0][:m] < 0.1)
    f["voiced_frac"] = float(voiced.mean())
    vf0 = f0[voiced] if voiced.sum() >= 5 else f0[fr > np.median(fr)]
    f["f0_median"] = float(np.median(vf0))
    f["f0_iqr_semitones"] = float(12 * np.log2((np.percentile(vf0, 75) + EPS) / (np.percentile(vf0, 25) + EPS)))
    f["f0_log2_median"] = float(np.log2(f["f0_median"] + EPS))

    # ---- timbre --------------------------------------------------------------
    mel = librosa.feature.melspectrogram(S=P, sr=sr, n_mels=64)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=20)
    for i in range(20):
        f[f"mfcc{i}_mean"] = float(mfcc[i].mean())
        f[f"mfcc{i}_std"] = float(mfcc[i].std())
    f["mfcc_delta_std"] = float(librosa.feature.delta(mfcc).std())
    return f


def work(item):
    try:
        out = features(item["audio_path"])
    except Exception as exc:  # keep going; the row records the failure
        out = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    out["id"] = item["id"]
    return out


def main():
    import multiprocessing as mp

    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True, help="original_subset.json (items with id, audio_path)")
    ap.add_argument("--out", required=True, help="output .pkl (pandas DataFrame)")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    items = json.load(open(a.subset, encoding="utf-8"))
    if a.limit:
        items = items[: a.limit]
    t0, rows = time.time(), []
    with mp.Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(work, items, chunksize=8), 1):
            rows.append(r)
            if k % 2000 == 0 or k == len(items):
                el = time.time() - t0
                print(f"{k}/{len(items)}  {el / 60:.1f} min  ETA {(len(items) - k) * el / k / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows).set_index("id")
    df.to_pickle(a.out)
    print(f"wrote {a.out}: {df.shape}, errors: {int(df['error'].notna().sum()) if 'error' in df else 0}")


if __name__ == "__main__":
    main()
