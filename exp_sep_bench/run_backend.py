"""Run one separation backend over the benchmark items.

For every item and every label it writes <out>/<backend>/<id>/<label>.target.wav and
<label>.residual.wav (native model rate) plus <out>/<backend>/timing.jsonl.
Each backend runs in its own conda env (see run_all.sh); imports are lazy.

Backends and how the 4 fixed labels map onto them:
  sam_large    current extract/remove_target (SAM-Audio-large, text = label, 10 s chunks,
               no reranking); target and residual are both model outputs.
  audiosep     AudioSep (text = label); residual = mix - target.
  tiger_dnr    TIGER-DnR (dialog / effect / music): vocals=dialog, background music=music,
               background sound=effect, noise=effect+music; residual = sum of the other stems.
  demucs       htdemucs: vocals=vocals, background music=drums+bass+other.
  melband      Mel-Band RoFormer vocals (KimberleyJensen): vocals=vocals, background music=other.
  mossformer2  ClearerVoice MossFormer2_SE_48K: vocals=enhanced, noise=mix-enhanced.
  deepfilter   DeepFilterNet3 (current human_voice_enhance): vocals=enhanced, noise=mix-enhanced.
Labels a backend cannot express are skipped (absent from its outputs).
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

REPO = Path(__file__).resolve().parents[1]


def load_mono(path, sr=None):
    import librosa
    x, s = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr and s != sr:
        x = librosa.resample(x, orig_sr=s, target_sr=sr)
        s = sr
    return x.astype(np.float32), s


def cuda_sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---------------------------------------------------------------- backends
# Each backend: init() -> state; separate(state, mix_path, labels) -> (sr, {label: (target, residual)})

class SamLarge:
    def __init__(self, args):
        sys.path.insert(0, str(REPO))
        import torch
        from tools.source_separation import SourceSeparationTool
        from tools.extract_remove_target import _separate_chunked
        self.torch = torch
        self.sep = _separate_chunked
        self.model, self.proc, self.device = SourceSeparationTool._load_model_and_processor()
        self.sr = self.proc.audio_sampling_rate

    PROMPTS: dict = {}  # label -> text actually sent to SAM (identity for the current tool)
    K = 1               # candidates; >1 reranks targets by CLAP(target, prompt), as SAM's text ranker does

    def __call__(self, mix_path, labels):
        x, _ = load_mono(mix_path, self.sr)
        wav = self.torch.from_numpy(x)[None]
        out = {}
        for lab in labels:
            prompt = self.PROMPTS.get(lab, lab)
            cands = [self.sep(self.model, self.proc, self.device, prompt, wav) for _ in range(self.K)]
            if self.K > 1:
                scores = self.ranker(extracted_audio=[self.torch.stack([c.target for c in cands])],
                                     descriptions=[prompt], sample_rate=self.sr)
                r = cands[int(scores.argmax())]
            else:
                r = cands[0]
            out[lab] = (r.target.numpy(), r.residual.numpy())
        return self.sr, out


# label -> clearer internal SAM prompt (the model-facing label set stays the same)
_SAM_MAPPED = {"vocals": "human voice", "background music": "instrumental music",
               "background sound": "sound effects", "noise": "background noise"}


class SamLargeMapped(SamLarge):
    PROMPTS = _SAM_MAPPED


class SamLargeRerank(SamLarge):
    K = 4

    def __init__(self, args):
        super().__init__(args)
        from sam_audio.model.config import ClapRankerConfig
        from sam_audio.ranking.clap import ClapRanker
        self.ranker = ClapRanker(ClapRankerConfig(checkpoint=None))  # CLAP on CPU


class SamLargeMappedRerank(SamLargeRerank):
    PROMPTS = _SAM_MAPPED


class AudioSep:
    def __init__(self, args):
        import torch
        root = Path(args.ext) / "audiosep"
        sys.path.insert(0, str(root))
        cwd = os.getcwd()
        os.chdir(root)  # CLAP_Encoder resolves its checkpoint relative to the repo
        try:
            from pipeline import build_audiosep
            self.model = build_audiosep("config/audiosep_base.yaml",
                                        "checkpoint/audiosep_base_4M_steps.ckpt", "cuda")
        finally:
            os.chdir(cwd)
        self.torch = torch
        self.sr = 32000

    def __call__(self, mix_path, labels):
        x, _ = load_mono(mix_path, self.sr)
        out = {}
        with self.torch.no_grad():
            for lab in labels:
                cond = self.model.query_encoder.get_query_embed(modality="text", text=[lab], device="cuda")
                inp = {"mixture": self.torch.from_numpy(x)[None, None].cuda(), "condition": cond}
                y = self.model.ss_model(inp)["waveform"].reshape(-1).float().cpu().numpy()[: len(x)]
                out[lab] = (y, x[: len(y)] - y)
        return self.sr, out


def _stem_backend(stems_fn, mapping, sr):
    """Generic adapter for fixed-stem models. mapping: label -> list of stem names."""
    def call(mix_path, labels):
        x, _ = load_mono(mix_path, sr)
        stems = stems_fn(x)
        out = {}
        for lab in labels:
            if lab not in mapping:
                continue
            n = min(len(v) for v in stems.values())
            tgt = sum(stems[s][:n] for s in mapping[lab])
            rest = [s for s in stems if s not in mapping[lab]]
            res = sum(stems[s][:n] for s in rest) if rest else x[:n] - tgt
            out[lab] = (tgt, res)
        return sr, out
    return call


class TigerDnR:
    def __init__(self, args):
        import torch
        sys.path.insert(0, str(Path(args.ext) / "tiger"))
        import look2hear.models
        self.torch = torch
        self.model = look2hear.models.TIGERDNR.from_pretrained(
            "JusperLee/TIGER-DnR", cache_dir=str(Path(args.weights) / "tiger")).cuda().eval()
        self.call = _stem_backend(self.stems, {
            "vocals": ["dialog"], "background music": ["music"], "background sound": ["effect"],
            "noise": ["effect", "music"]}, 44100)

    def stems(self, x):
        with self.torch.no_grad():
            d, e, m = self.model(self.torch.from_numpy(x)[None, None].cuda())
        f = lambda t: t.reshape(-1).float().cpu().numpy()
        return {"dialog": f(d), "effect": f(e), "music": f(m)}

    def __call__(self, mix_path, labels):
        return self.call(mix_path, labels)


class Demucs:
    def __init__(self, args):
        import torch
        torch.hub.set_dir(str(Path(args.weights) / "torch_hub"))
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        self.torch, self.apply = torch, apply_model
        self.model = get_model("htdemucs").cuda().eval()
        sr = self.model.samplerate
        self.call = _stem_backend(self.stems, {"vocals": ["vocals"],
                                               "background music": ["drums", "bass", "other"]}, sr)

    def stems(self, x):
        t = self.torch.from_numpy(x)[None].repeat(self.model.audio_channels, 1)
        ref = t.mean(0)
        t = (t - ref.mean()) / (ref.std() + 1e-8)
        with self.torch.inference_mode():
            s = self.apply(self.model, t[None].cuda(), device="cuda", split=True, overlap=0.25,
                           progress=False)[0]
        s = s * (ref.std() + 1e-8) + ref.mean()
        return {n: s[i].mean(0).cpu().numpy() for i, n in enumerate(self.model.sources)}

    def __call__(self, mix_path, labels):
        return self.call(mix_path, labels)


class MelBand:
    def __init__(self, args):
        import torch
        root = Path(args.ext) / "mss"
        sys.path.insert(0, str(root))
        from utils.settings import get_model_from_config
        from utils.model_utils import demix
        w = Path(args.weights) / "melband"
        self.model, self.cfg = get_model_from_config("mel_band_roformer", str(w / "config.yaml"))
        sd = torch.load(str(w / "MelBandRoformer.ckpt"), map_location="cpu", weights_only=False)
        self.model.load_state_dict(sd.get("state_dict", sd) if isinstance(sd, dict) else sd)
        self.model = self.model.cuda().eval()
        self.torch, self.demix = torch, demix
        self.call = _stem_backend(self.stems, {"vocals": ["vocals"], "background music": ["other"]},
                                  self.cfg.audio.sample_rate)

    def stems(self, x):
        t = self.torch.from_numpy(np.stack([x, x]))
        res = self.demix(self.cfg, self.model, t, self.torch.device("cuda:0"), "mel_band_roformer")
        voc = np.asarray(res["vocals"]).mean(0)
        return {"vocals": voc, "other": x[: len(voc)] - voc}

    def __call__(self, mix_path, labels):
        return self.call(mix_path, labels)


class MossFormer2:
    def __init__(self, args):
        d = Path(args.weights) / "clearvoice"
        d.mkdir(parents=True, exist_ok=True)
        os.chdir(d)  # ClearerVoice downloads checkpoints relative to cwd
        from clearvoice import ClearVoice
        self.cv = ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"])
        self.call = _stem_backend(self.stems, {"vocals": ["speech"], "noise": ["noise"]}, 48000)
        self._path = None

    def stems(self, x):
        out = self.cv(input_path=str(self._path), online_write=False)
        if isinstance(out, dict):
            out = next(iter(out.values()))
        y = np.asarray(out, dtype=np.float32).reshape(-1)[: len(x)]
        return {"speech": y, "noise": x[: len(y)] - y}

    def __call__(self, mix_path, labels):
        # ClearVoice reads the file itself (resampling to 48 kHz internally)
        self._path = Path(mix_path).resolve()
        return self.call(mix_path, labels)


class DeepFilter:
    def __init__(self, args):
        import torch
        from df.enhance import enhance, init_df
        self.torch, self.enhance = torch, enhance
        self.model, self.state, _ = init_df()
        sr = self.state.sr()
        self.call = _stem_backend(self.stems, {"vocals": ["speech"], "noise": ["noise"]}, sr)

    def stems(self, x):
        y = self.enhance(self.model, self.state, self.torch.from_numpy(x)[None], pad=True)
        y = y.reshape(-1).numpy()[: len(x)]
        return {"speech": y, "noise": x[: len(y)] - y}

    def __call__(self, mix_path, labels):
        return self.call(mix_path, labels)


class Hybrid:
    """Mel-Band RoFormer splits voice V / non-voice A = mix - V; TIGER-DnR then splits A into
    music / effects (its dialog stem, i.e. voice leakage, is dropped).
      vocals -> V            background music -> TIGER(A).music
      noise  -> A            background sound -> TIGER(A).effect
    remove = mix - extract for every label."""

    def __init__(self, args):
        self.mb = MelBand(args)
        self.tg = TigerDnR(args)

    def __call__(self, mix_path, labels):
        x, _ = load_mono(mix_path, 44100)
        v = self.mb.stems(x)["vocals"]
        n = min(len(v), len(x))
        v, x = v[:n], x[:n]
        a = x - v
        st = self.tg.stems(a.astype(np.float32))
        m = min(n, len(st["music"]))
        ext = {"vocals": v[:m], "noise": a[:m], "background music": st["music"][:m],
               "background sound": st["effect"][:m]}
        return 44100, {lab: (ext[lab], x[:m] - ext[lab]) for lab in labels if lab in ext}


BACKENDS = {"hybrid": Hybrid, "sam_large": SamLarge, "sam_large_mapped": SamLargeMapped,
            "sam_large_rerank": SamLargeRerank, "sam_large_mapped_rerank": SamLargeMappedRerank, "audiosep": AudioSep, "tiger_dnr": TigerDnR, "demucs": Demucs,
            "melband": MelBand, "mossformer2": MossFormer2, "deepfilter": DeepFilter}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    ap.add_argument("--data", required=True, help="dir with items.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ext", required=True, help="dir with cloned model repos")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.data, a.out = str(Path(a.data).resolve()), str(Path(a.out).resolve())

    import torch
    torch.manual_seed(a.seed)
    items = [json.loads(l) for l in open(Path(a.data) / "items.jsonl")]
    if a.limit:
        by = {}
        for it in items:
            by.setdefault(it["scenario"], []).append(it)
        items = [it for v in by.values() for it in v[: a.limit]]
    t0 = time.time()
    be = BACKENDS[a.backend](a)
    load_s = time.time() - t0
    out_root = Path(a.out) / a.backend
    out_root.mkdir(parents=True, exist_ok=True)
    tf = open(out_root / "timing.jsonl", "w")
    tf.write(json.dumps({"load_s": load_s}) + "\n")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for k, it in enumerate(items):
        mix = Path(a.data) / it["dir"] / "mix.wav"
        cuda_sync()
        t = time.time()
        sr, res = be(str(mix), list(it["labels"]))
        cuda_sync()
        dt = time.time() - t
        d = out_root / it["id"]
        d.mkdir(parents=True, exist_ok=True)
        for lab, (tgt, rsd) in res.items():
            sf.write(d / f"{lab}.target.wav", np.asarray(tgt, np.float32), sr, subtype="FLOAT")
            sf.write(d / f"{lab}.residual.wav", np.asarray(rsd, np.float32), sr, subtype="FLOAT")
        tf.write(json.dumps({"id": it["id"], "sec": dt, "labels": sorted(res)}) + "\n")
        tf.flush()
        if k % 10 == 0:
            print(f"[{a.backend}] {k + 1}/{len(items)} {dt:.2f}s", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
    tf.write(json.dumps({"peak_gb": peak, "total_s": time.time() - t0}) + "\n")
    print(f"[{a.backend}] done, peak {peak:.1f} GB")


if __name__ == "__main__":
    main()
