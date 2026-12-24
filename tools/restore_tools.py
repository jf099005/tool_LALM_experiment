"""Restoration-oriented speed tools (added 2026-12-24 for noise_restore/).

- time_stretch_hq  Rubber Band (via `pedalboard`) instead of librosa's phase vocoder: same meaning of
                   `rate` as time_stretch, pitch unchanged, transients kept sharper.
- change_speed     plain resampling: speed and pitch change together (tape speed), the exact inverse of
                   a sped-up / slowed-down recording, which time_stretch cannot undo.

Catalogue only (_tool_table.py): not registered in tools_registry.py, so the model-facing toolset and
the stage-1 system prompt are unchanged.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

from .abstract_tool import ToolValidationError
from .pitch_time import TimeStretchTool, _load_audio, _save_wav


def _rate(parameters: Dict[str, Any]) -> float:
    rate = float(parameters["rate"])
    if not 0.1 <= rate <= 10:
        raise ToolValidationError("rate must be between 0.1 and 10.")
    return rate


class _RateTool(TimeStretchTool):  # inherits schema (audio_path, rate), execute_batch, output handling
    @classmethod
    def execute(cls, parameters: Dict[str, Any], output_path: str) -> Dict[str, Any]:
        cls.validate_parameters(parameters)
        rate = _rate(parameters)
        audio_path = Path(parameters["audio_path"])
        if not audio_path.exists():
            raise ToolValidationError(f"Audio file not found: {audio_path}")
        audio, sr = _load_audio(audio_path)
        _save_wav(Path(output_path), cls._process(audio, sr, rate), sr)
        return {"audio_path": str(audio_path), "rate": rate, "status": "success",
                "output_path": str(output_path), "message": f"{cls.name()} completed successfully."}

    @classmethod
    def _process(cls, audio: np.ndarray, sr: int, rate: float) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class TimeStretchHQTool(_RateTool):
    @classmethod
    def name(cls) -> str:
        return "time_stretch_hq"

    @classmethod
    def description(cls) -> str:
        return ("Time-stretch an audio file by a fixed rate without changing its pitch, using Rubber Band. "
                "Requires audio_path and rate (rate > 1 speeds up/shortens, rate < 1 slows down/lengthens).")

    @classmethod
    def _process(cls, audio, sr, rate):
        try:
            import pedalboard
        except ImportError as exc:
            raise ToolValidationError("pedalboard is required: pip install pedalboard") from exc
        return np.asarray(pedalboard.time_stretch(audio[None], sr, stretch_factor=rate)).reshape(-1)


class ChangeSpeedTool(_RateTool):
    @classmethod
    def name(cls) -> str:
        return "change_speed"

    @classmethod
    def description(cls) -> str:
        return ("Change the playback speed of an audio file by resampling; the pitch changes with it (tape speed). "
                "Requires audio_path and rate (rate > 1 faster and higher, rate < 1 slower and lower).")

    @classmethod
    def _process(cls, audio, sr, rate):
        import librosa
        return librosa.resample(audio, orig_sr=sr * rate, target_sr=sr)
