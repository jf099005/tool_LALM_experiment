"""Audio file helpers shared by the data generators and the RL rollout: timestamps, duration,
WAV conversion, and moving a tool's output into place.

The only copy: `tools_registry.py` (stage 1, benchmark, stage 3), stage 2's `tool_appliers.py`
and `audio_edit/` all import from here. librosa / soundfile are imported lazily.
"""

from __future__ import annotations

import shutil
import wave
from pathlib import Path


def format_timestamp(seconds: float) -> str:
    """Seconds as HH:MM:SS.mmm, always rounding *down* (with a tiny epsilon for float repr
    error), so a formatted timestamp never lies past the true end of the clip -- these are fed
    straight back into begin/end bounds checks against the actual frame count."""
    total_millis = int((max(0.0, seconds) - 1e-6) * 1000)
    total_millis = max(0, total_millis)
    whole, millis = divmod(total_millis, 1000)
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def get_duration_seconds(path: Path) -> float:
    """Tolerant duration read: stdlib `wave` alone can't parse every real-world WAV."""
    path = Path(path)
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate)
    except Exception:
        pass

    import librosa

    return float(librosa.get_duration(path=str(path)))


def is_plain_pcm_wav(path: Path) -> bool:
    """Whether stdlib `wave` can open this file. Real corpora (this repo has hit it with
    the 2025 DCASE AudioQA audio) contain '.wav' files in WAV_FORMAT_EXTENSIBLE or other
    variants `wave` can't parse even though the audio itself is perfectly valid --
    `normalize.py`/`clipping.py` use stdlib `wave` directly (unlike denoise.py's tolerant
    3-backend loader), so left unconverted these fail every tool call, not just once."""
    try:
        with wave.open(str(path), "rb"):
            return True
    except Exception:
        return False


def ensure_wav(path: Path, work_dir: Path) -> Path:
    """Return a plain PCM16 mono WAV copy of `path`, re-encoding whenever the source
    isn't already one -- either a non-WAV format, or a WAV variant stdlib `wave` can't
    parse (see `is_plain_pcm_wav`). Most tools here only accept WAV input (see
    clipping.py/denoise.py's explicit checks)."""
    path = Path(path)
    if path.suffix.lower() == ".wav" and is_plain_pcm_wav(path):
        return path

    import librosa
    import numpy as np

    audio, sr = librosa.load(str(path), sr=None, mono=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / f"{path.stem}.wav"

    audio = np.clip(audio, -1.0, 1.0)
    int_samples = (audio * np.iinfo(np.int16).max).astype(np.int16)
    with wave.open(str(out_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sr)
        wav_file.writeframes(int_samples.tobytes())

    return out_path


def finalize_output(produced_path: Path, desired_path: Path) -> Path:
    """Move a tool's auto-named output to the chain's desired file name.

    `shutil.move` (not `Path.replace`/`os.rename`) because some tools -- clipping.py in
    particular -- always write next to their *input* file regardless of any requested
    output path; when that input is still the original source audio (chain step 1, before
    anything has been copied under --output-dir), the produced file can sit on a different
    filesystem than the destination, and a plain rename fails with EXDEV.
    """
    produced_path = Path(produced_path)
    desired_path = Path(desired_path)
    if produced_path == desired_path:
        return desired_path
    desired_path.parent.mkdir(parents=True, exist_ok=True)
    if desired_path.exists():
        desired_path.unlink()
    shutil.move(str(produced_path), str(desired_path))
    return desired_path
