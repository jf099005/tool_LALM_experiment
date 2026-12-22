"""Apply a candidate speech enhancer to a list of clips (A/B against human_voice_enhance).

  python run_enhancer.py --model unipase|reuse --items items.json --out_dir DIR --ext EXT_DIR --weights W
items.json: [{"id": ..., "audio": path}, ...]. Writes DIR/<id>.wav (mono PCM16, same rate and
length as the input, like tools/human_voice_enhance.py) and DIR/timing.jsonl. Resumable.

  unipase  UniPASE (Rong et al., IEEE TASLP 2026), official inference_long chunking (8 s segments,
           4 s hop), default settings (PLC on), output rate = input rate.
  reuse    NVIDIA RE-USE (SEMamba, arXiv 2603.02641), official inference.py processing at the
           input rate (no BWE), whole clip in one pass.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def load_unipase(ext, weights):
    root = Path(ext) / "unipase"
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "inference"))
    from models.unipase import UniPASE
    import inference_long as il
    w = Path(weights) / "unipase"
    model = UniPASE(dewavlm_ckpt_path=str(w / "DeWavLM-Omni.pt"), adapter_ckpt_path=str(w / "Adapter.pt"),
                    vocoder_ckpt_path=str(w / "Vocoder_DWO-L1.pt"),
                    postnet_ckpt_path=str(w / "PostNet.pt")).cuda().eval()

    def run(inp, out):
        il.inference_file(inp, out, model)
    return run


def load_reuse(ext, weights):
    root = Path(ext) / "reuse"
    sys.path.insert(0, str(root))
    os.chdir(root)
    import torch.nn as nn
    import torchaudio
    from models.stfts import mag_phase_stft, mag_phase_istft
    from models.generator_SEMamba_time_d4 import SEMamba
    from utils.util import load_config, pad_or_trim_to_match
    cfg = load_config(str(root / "config.json"))
    n_fft, hop, win = cfg["stft_cfg"]["n_fft"], cfg["stft_cfg"]["hop_size"], cfg["stft_cfg"]["win_size"]
    cf, base_sr = cfg["model_cfg"]["compress_factor"], cfg["stft_cfg"]["sampling_rate"]
    model = SEMamba.from_pretrained(str(root), cfg=cfg).cuda().eval()
    relu = nn.ReLU()
    even = lambda v: (lambda x: x if x % 2 == 0 else x + 1)(int(round(v)))

    @torch.no_grad()
    def run(inp, out):
        wav, sr = torchaudio.load(inp)
        wav = wav.mean(0, keepdim=True).cuda()
        nf, hp, wn = even(n_fft * sr // base_sr), even(hop * sr // base_sr), even(win * sr // base_sr)
        mag, pha, _ = mag_phase_stft(wav, n_fft=nf, hop_size=hp, win_size=wn, compress_factor=cf,
                                     center=True, addeps=False)
        amp_g, pha_g, _ = model(mag, pha)
        m = torch.expm1(relu(amp_g))
        amp_g[:, :, (torch.sum(m == 0, 1) / m.shape[1] > 0.5)[0]] = 0  # official sweep-artifact fix
        y = mag_phase_istft(amp_g, pha_g, nf, hp, wn, cf)
        y = pad_or_trim_to_match(wav, y, pad_value=1e-8)
        sf.write(out, np.clip(y[0].cpu().numpy(), -1, 1), sr, subtype="PCM_16")
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["unipase", "reuse"])
    ap.add_argument("--items", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--weights", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    items = json.load(open(a.items))
    t0 = time.time()
    run = {"unipase": load_unipase, "reuse": load_reuse}[a.model](a.ext, a.weights)
    tf = open(out / "timing.jsonl", "a")
    tf.write(json.dumps({"load_s": time.time() - t0}) + "\n")
    for k, it in enumerate(items):
        dst = out / f"{it['id']}.wav"
        if dst.exists():
            continue
        info = sf.info(it["audio"])
        t = time.time()
        tmp = out / f".{it['id']}.tmp.wav"
        try:
            run(it["audio"], str(tmp))
            y, sr = sf.read(str(tmp), dtype="float32", always_2d=True)
            y = y.mean(1)
            if sr != info.samplerate:  # keep the input rate (tools/human_voice_enhance contract)
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=info.samplerate)
            y = y[: info.frames] if len(y) >= info.frames else np.pad(y, (0, info.frames - len(y)))
            sf.write(str(dst), np.clip(y, -1, 1), info.samplerate, subtype="PCM_16")
            tmp.unlink(missing_ok=True)
            tf.write(json.dumps({"id": it["id"], "sec": time.time() - t, "dur": info.duration}) + "\n")
        except Exception as e:  # noqa: BLE001
            tf.write(json.dumps({"id": it["id"], "error": repr(e)[:300]}) + "\n")
            torch.cuda.empty_cache()
        tf.flush()
        if k % 100 == 0:
            print(f"[{a.model}] {k + 1}/{len(items)}", flush=True)
    print(f"[{a.model}] done, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
