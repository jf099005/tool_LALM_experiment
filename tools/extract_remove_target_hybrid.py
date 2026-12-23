"""extract_target / remove_target backed by fixed-stem separators instead of SAM-Audio.

Same tool names, description, schema and fixed label set as tools/extract_remove_target.py
(the classes subclass those), so the model-facing system prompt is byte-identical; only the
separation backend changes. Benchmark that motivated the switch: experiment_logs/2026-11-18_sep_bench_results.md (
148 synthetic mixtures with reference stems), where this pipeline beat SAM-Audio-large on
every label (median SI-SDRi, e.g. vocals-in-music 15.0 vs 8.1 dB, background music in
speech+music+sfx 16.1 vs 6.3 dB) and SAM's "noise" prompt returned the *speech* as target
(target/residual swapped, SI-SDRi -29 dB).

Pipeline (mono, 44.1 kHz internally; output resampled back to the input rate and length):
  1. Mel-Band RoFormer vocals (KimberleyJensen checkpoint, ZFTurbo MSS code): mix -> V
     (all human voice: speech and singing), A = mix - V.
  2. Only for "background music"/"background sound": TIGER-DnR on A -> music / effect stems
     (its dialog stem, i.e. voice leakage, is dropped).
  Label -> extracted signal:  vocals: V | noise: A | background music: TIGER(A).music |
  background sound: TIGER(A).effect.   remove_target saves mix - extracted.

Runs in the `sep_hybrid` env (tools/setup_local_heavy_envs.sh build_sep_hybrid). Code repos
and weights live under <env prefix>/sep_hybrid_assets (override: SEP_HYBRID_ROOT):
  mss/  tiger/  weights/melband/{config.yaml,MelBandRoformer.ckpt}  weights/tiger/ (HF cache)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .abstract_tool import ToolValidationError
from .extract_remove_target import ExtractTargetTool, RemoveTargetTool

_SR = 44100
_TIGER_CHUNK_S = 30.0   # TIGER memory grows with length; longer inputs are split with a crossfade
_TIGER_FADE_S = 1.0
_CACHE: Dict[str, Any] = {}


def _assets() -> Path:
    return Path(os.environ.get("SEP_HYBRID_ROOT") or Path(sys.prefix) / "sep_hybrid_assets")


def _device():
    import torch
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _melband():
    if "melband" not in _CACHE:
        import torch
        root = _assets()
        sys.path.insert(0, str(root / "mss"))
        from utils.settings import get_model_from_config
        from utils.model_utils import demix
        w = root / "weights" / "melband"
        model, cfg = get_model_from_config("mel_band_roformer", str(w / "config.yaml"))
        sd = torch.load(str(w / "MelBandRoformer.ckpt"), map_location="cpu", weights_only=False)
        model.load_state_dict(sd.get("state_dict", sd) if isinstance(sd, dict) else sd)
        _CACHE["melband"] = (model.to(_device()).eval(), cfg, demix)
    return _CACHE["melband"]


def _tiger():
    if "tiger" not in _CACHE:
        root = _assets()
        sys.path.insert(0, str(root / "tiger"))
        import look2hear.models
        model = look2hear.models.TIGERDNR.from_pretrained(
            "JusperLee/TIGER-DnR", cache_dir=str(root / "weights" / "tiger"))
        _CACHE["tiger"] = model.to(_device()).eval()
    return _CACHE["tiger"]


def _vocals(x: np.ndarray) -> np.ndarray:
    import torch
    model, cfg, demix = _melband()
    res = demix(cfg, model, torch.from_numpy(np.stack([x, x])), _device(), "mel_band_roformer")
    v = np.asarray(res["vocals"], dtype=np.float32).mean(0)
    return v[: len(x)] if len(v) >= len(x) else np.pad(v, (0, len(x) - len(v)))


def _tiger_stems(a: np.ndarray) -> Dict[str, np.ndarray]:
    import torch
    model = _tiger()
    n, chunk, fade = len(a), int(_TIGER_CHUNK_S * _SR), int(_TIGER_FADE_S * _SR)
    out = {"music": np.zeros(n, np.float32), "effect": np.zeros(n, np.float32)}
    weight = np.zeros(n, np.float32)
    start = 0
    while start < n:
        end = min(n, start + chunk)
        seg = torch.from_numpy(np.ascontiguousarray(a[start:end]))[None, None].to(_device())
        with torch.no_grad():
            _, effect, music = model(seg)
        w = np.ones(end - start, np.float32)
        if start > 0:
            k = min(fade, end - start)
            w[:k] = np.linspace(0, 1, k, dtype=np.float32)
        if end < n:
            k = min(fade, end - start)
            w[-k:] = np.minimum(w[-k:], np.linspace(1, 0, k, dtype=np.float32))
        for name, t in (("music", music), ("effect", effect)):
            y = t.reshape(-1).float().cpu().numpy()[: end - start]
            y = np.pad(y, (0, end - start - len(y)))
            out[name][start:end] += w * y
        weight[start:end] += w
        if end == n:
            break
        start = end - fade
    return {k: v / np.maximum(weight, 1e-6) for k, v in out.items()}


def _separate(audio_path: Path, label: str):
    """Returns (mix, extracted, sample_rate) at the input file's rate and length."""
    import librosa
    import soundfile as sf

    if not audio_path.exists():
        raise ToolValidationError(f"Audio file not found: {audio_path}")
    raw, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    raw = raw.mean(1)
    if raw.size == 0:
        raise ToolValidationError("Input audio is empty.")
    x = librosa.resample(raw, orig_sr=sr, target_sr=_SR) if sr != _SR else raw
    v = _vocals(x)
    a = x - v
    if label == "vocals":
        y = v
    elif label == "noise":
        y = a
    elif label in ("background music", "background sound"):
        y = _tiger_stems(a)["music" if label == "background music" else "effect"]
    else:
        raise ToolValidationError(f"Unsupported target_description: {label}")
    if sr != _SR:
        y = librosa.resample(y, orig_sr=_SR, target_sr=sr)
    y = y[: len(raw)] if len(y) >= len(raw) else np.pad(y, (0, len(raw) - len(y)))
    return raw, y.astype(np.float32), sr


def _write(path: Path, y: np.ndarray, sr: int) -> None:
    import soundfile as sf
    sf.write(str(path), np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")


class _HybridMixin:
    _SUFFIX = ""   # output file suffix
    _VERB = ""     # for the status message

    @classmethod
    def _pick(cls, mix: np.ndarray, extracted: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @classmethod
    def execute(cls, parameters: Dict[str, Any]) -> Dict[str, Any]:
        cls.validate_parameters(parameters)
        return cls._run_hybrid(parameters)

    @classmethod
    def execute_batch(cls, parameters_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not isinstance(parameters_list, list):
            raise ToolValidationError("parameters_list must be a list of parameter dictionaries.")
        results = []
        for p in parameters_list:
            cls.validate_parameters(p)
            results.append(cls._run_hybrid(p))
        return results

    @classmethod
    def _run_hybrid(cls, parameters: Dict[str, Any]) -> Dict[str, Any]:
        audio_path = Path(parameters["audio_path"])
        label = parameters["target_description"]
        mix, y, sr = _separate(audio_path, label)
        out = audio_path.parent / f"{audio_path.stem}_{label.replace(' ', '_')}_{cls._SUFFIX}.wav"
        _write(out, cls._pick(mix, y), sr)
        return {"audio_path": str(audio_path), "target_description": label, "status": "success",
                "output_path": str(out),
                "message": f"Source {cls._VERB} completed (Mel-Band RoFormer + TIGER-DnR)."}


# Mixin first so its execute/execute_batch override the SAM ones; name/description/schema
# come from the SAM classes unchanged.
class HybridExtractTargetTool(_HybridMixin, ExtractTargetTool):
    _SUFFIX, _VERB = "extracted", "extraction"

    @classmethod
    def _pick(cls, mix, extracted):
        return extracted


class HybridRemoveTargetTool(_HybridMixin, RemoveTargetTool):
    _SUFFIX, _VERB = "removed", "removal"

    @classmethod
    def _pick(cls, mix, extracted):
        return mix - extracted
