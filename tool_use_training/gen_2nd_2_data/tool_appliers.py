"""Stage 2's config-driven appliers for the real `tools/`-package tools.

Each tool gets one applier function:

    params, output_path = APPLIERS[name](tool_cfg, audio_path, output_path, rng, duration)

`tool_cfg` is that tool's sub-dict from tool_config.json (`{"enabled", "weight", "params",
...}`); `params` is the exact argument dict passed to the tool's `execute()`, so it doubles
as the ground-truth record of what was applied. Parameter *values* are drawn here from
`tool_cfg["params"]`'s ranges (see tool_config.json's top-level comment for the spec
format); audio_begin/audio_end for whole-clip tools and clipping's cut point are computed
from the real duration, not drawn from config, since they depend on the specific clip.

Light tools (clipping/denoise/pitch_shift/time_stretch/the normalize family) run in-process
-- this module needs an env with librosa/soundfile/scipy. Heavy ML tools
(remove_target/extract_target/human_voice_enhance/super_resolution) are dispatched one call at a
time through `tools/heavy_tool_pool.py` in that tool's own conda env (`tool_cfg["env"]`), same
split as `tools_registry._run_tool_subprocess`. Inside `heavy_tool_pool.serve(...)` (which
build_dataset.py wraps its generation loop in) each call goes to a persistent per-env server so
the model loads once; outside it, each call is a one-shot `tool_batch_execute.py` subprocess that reloads the model.
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import heavy_tool_pool  # noqa: E402
from tools.audio_utils import finalize_output, format_timestamp  # noqa: E402
from tools.clipping import ClippingTool  # noqa: E402
from tools.denoise import DenoiseTool  # noqa: E402
from tools.normalize import (  # noqa: E402
    AmplitudeNormalizeTool,
    DCOffsetRemovalTool,
    LoudnessNormalizeTool,
    PreEmphasisTool,
    SpectralNormalizeTool,
    TrimSilenceTool,
)
from tools.pitch_time import PitchShiftTool, TimeStretchTool  # noqa: E402


def _full_segment(duration: float) -> Tuple[str, str]:
    return format_timestamp(0.0), format_timestamp(duration)


# ---------------------------------------------------------------------------
# Parameter draw engine, driven entirely by tool_config.json's per-tool `params`.
# ---------------------------------------------------------------------------

def _draw_value(spec: Dict[str, Any], rng: random.Random) -> Any:
    kind = spec["kind"]
    if kind == "choice":
        return rng.choice(spec["values"])
    if kind == "uniform":
        value = rng.uniform(spec["min"], spec["max"])
        if "round" in spec:
            value = round(value, spec["round"])
        return value
    if kind == "randint":
        return rng.randint(spec["min"], spec["max"])
    if kind == "fixed":
        return spec["value"]
    raise ValueError(f"Unknown param spec kind: {kind!r}")


def draw_params(tool_cfg: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """Draw one dict of {param_name: value} from a tool's tool_config.json `params`.

    Dict order matters: a param with `only_if` is skipped unless the param it
    references was *already* drawn (earlier in the same dict) with a matching value --
    e.g. denoise's `noise_factor`/`sensitivity` only fire for their matching `algorithm`.
    """
    drawn: Dict[str, Any] = {}
    for name, spec in tool_cfg.get("params", {}).items():
        only_if = spec.get("only_if")
        if only_if and drawn.get(only_if["param"]) not in only_if["values"]:
            continue
        drawn[name] = _draw_value(spec, rng)
    return drawn


# ---------------------------------------------------------------------------
# Heavy-tool subprocess dispatch (mirrors tools_registry._run_tool_subprocess).
# ---------------------------------------------------------------------------

def _run_tool_subprocess(tool_name: str, env_python: str, params: Dict[str, Any]) -> Dict[str, Any]:
    # Persistent per-env server when build_dataset.py's `heavy_tool_pool.serve(...)` is
    # active (model loaded once, GPU calls serialized); one-shot subprocess otherwise.
    return heavy_tool_pool.run_tool(tool_name, env_python, params)


def heavy_env_pythons(tool_config: Dict[str, Any], tool_names: list[str]) -> list[str]:
    """Conda-env pythons of the heavy tools among `tool_names` (for `heavy_tool_pool.serve`)."""
    tools_cfg = tool_config.get("tools", {})
    return sorted({tools_cfg[name]["env"] for name in tool_names if tools_cfg.get(name, {}).get("env")})


# ---------------------------------------------------------------------------
# Light-tool appliers (in-process).
# ---------------------------------------------------------------------------

def _apply_clipping(tool_cfg, audio_path: Path, output_path: Path, rng: random.Random, duration: float):
    drawn = draw_params(tool_cfg, rng)
    fraction = drawn.get("clip_fraction", rng.uniform(0.4, 0.9))
    end = max(min(duration, 0.5), duration * fraction)
    params = {
        "audio_path": str(audio_path),
        "audio_begin": format_timestamp(0.0),
        "audio_end": format_timestamp(end),
    }
    result = ClippingTool.execute(params)
    final_path = finalize_output(Path(result["clip_path"]), output_path)
    return params, final_path


def _apply_denoise(tool_cfg, audio_path: Path, output_path: Path, rng: random.Random, duration: float):
    drawn = draw_params(tool_cfg, rng)
    params: Dict[str, Any] = {"audio_path": str(audio_path), **drawn}
    result = DenoiseTool.execute(params, str(output_path))
    return params, Path(result["output_path"])


def _apply_pitch_shift(tool_cfg, audio_path: Path, output_path: Path, rng: random.Random, duration: float):
    drawn = draw_params(tool_cfg, rng)
    params = {"audio_path": str(audio_path), **drawn}
    result = PitchShiftTool.execute(params, str(output_path))
    return params, Path(result["output_path"])


def _apply_time_stretch(tool_cfg, audio_path: Path, output_path: Path, rng: random.Random, duration: float):
    drawn = draw_params(tool_cfg, rng)
    params = {"audio_path": str(audio_path), **drawn}
    result = TimeStretchTool.execute(params, str(output_path))
    return params, Path(result["output_path"])


def _make_full_segment_applier(tool_cls):
    def _apply(tool_cfg, audio_path: Path, output_path: Path, rng: random.Random, duration: float):
        drawn = draw_params(tool_cfg, rng)
        begin, end = _full_segment(duration)
        params = {
            "audio_path": str(audio_path),
            "audio_begin": begin,
            "audio_end": end,
            **drawn,
        }
        result = tool_cls.execute(params, str(output_path))
        return params, Path(result["output_path"])

    return _apply


# Heavy tools dispatched via `_run_tool_subprocess` where the real tool requires an
# explicit `output_path` (see tools/abstract_tool.Tool.requires_output_path) --
# `remove_target`/`extract_target` don't need one and are omitted here.
_HEAVY_TOOLS_REQUIRING_OUTPUT_PATH = {"human_voice_enhance", "super_resolution",
                                     "music_source_separation", "speech_enhance", "vad_keep_speech",
                                     "speech_restore_voicefixer", "dereverb_wpe"}


def _make_heavy_applier(tool_name: str):
    def _apply(tool_cfg, audio_path: Path, output_path: Path, rng: random.Random, duration: float):
        drawn = draw_params(tool_cfg, rng)
        env_python = tool_cfg["env"]
        params = {"audio_path": str(audio_path), **drawn}
        call_params = dict(params)
        staged: Optional[Path] = None
        if tool_name in _HEAVY_TOOLS_REQUIRING_OUTPUT_PATH:
            call_params["output_path"] = str(output_path)
        else:
            # extract_target/remove_target write their result next to their *input*. At chain
            # step 1 that input is the original corpus file, so run on a private copy in this
            # sample's own directory instead of writing into (possibly read-only, shared) source
            # dirs -- and so concurrent samples that draw the same source can't collide.
            output_path.parent.mkdir(parents=True, exist_ok=True)
            staged = output_path.parent / f"_in_{output_path.stem}{Path(audio_path).suffix}"
            shutil.copy(str(audio_path), str(staged))
            call_params["audio_path"] = str(staged)
        try:
            result = _run_tool_subprocess(tool_name, env_python, call_params)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        final_path = finalize_output(Path(result["output_path"]), output_path)
        return params, final_path

    return _apply


ApplierFn = Callable[[Dict[str, Any], Path, Path, random.Random, float], Tuple[Dict[str, Any], Path]]

APPLIERS: Dict[str, ApplierFn] = {
    "clipping": _apply_clipping,
    "denoise": _apply_denoise,
    "pitch_shift": _apply_pitch_shift,
    "time_stretch": _apply_time_stretch,
    "trim_silence": _make_full_segment_applier(TrimSilenceTool),
    "amplitude_normalize": _make_full_segment_applier(AmplitudeNormalizeTool),
    "loudness_normalize": _make_full_segment_applier(LoudnessNormalizeTool),
    "remove_dc_offset": _make_full_segment_applier(DCOffsetRemovalTool),
    "spectral_normalize": _make_full_segment_applier(SpectralNormalizeTool),
    "pre_emphasis": _make_full_segment_applier(PreEmphasisTool),
    "remove_target": _make_heavy_applier("remove_target"),
    "extract_target": _make_heavy_applier("extract_target"),
    "human_voice_enhance": _make_heavy_applier("human_voice_enhance"),
    "super_resolution": _make_heavy_applier("super_resolution"),
    "music_source_separation": _make_heavy_applier("music_source_separation"),
    "speech_enhance": _make_heavy_applier("speech_enhance"),
    "vad_keep_speech": _make_heavy_applier("vad_keep_speech"),
    "speech_restore_voicefixer": _make_heavy_applier("speech_restore_voicefixer"),
    "dereverb_wpe": _make_heavy_applier("dereverb_wpe"),
}


def load_tool_config(path: Path) -> Dict[str, Any]:
    """Load tool_config.json; a heavy tool's `env` may use environment variables
    (e.g. "${DATA_ROOT}/conda_envs/sam_audio/bin/python" on the local PC, whose data-disk
    mount point isn't fixed)."""
    import os

    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    for cfg in config.get("tools", {}).values():
        if cfg.get("env"):
            cfg["env"] = os.path.expandvars(cfg["env"])
    return config


def available_tool_names(tool_config: Dict[str, Any]) -> list[str]:
    """Enabled tools that both have an applier registered and (for heavy tools whose
    config carries an `env`) whose conda env python actually exists on this machine."""
    names = []
    for name, cfg in tool_config.get("tools", {}).items():
        if not cfg.get("enabled", False):
            continue
        if name not in APPLIERS:
            continue
        env_python = cfg.get("env")
        if env_python and not Path(env_python).exists():
            print(f"WARNING: skipping enabled tool {name!r}: its env python {env_python} does not exist",
                  file=sys.stderr)
            continue
        names.append(name)
    return sorted(names)


def tool_weights(tool_config: Dict[str, Any], tool_names: list[str]) -> list[float]:
    tools_cfg = tool_config.get("tools", {})
    return [float(tools_cfg[name].get("weight", 1.0)) for name in tool_names]
