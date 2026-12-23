#!/bin/bash
# Build the three heavy-tool conda envs on the local PC's data disk (one env per tool, as on
# the cluster; never imported into the main env -- they run as tools/heavy_tool_server.py).
#
#   tools/setup_local_heavy_envs.sh [deepfilternet] [audiosr] [sam_audio] [extra_tools] [extra_tools2] [sep_hybrid]
#   (default: all six)
#
#   extra_tools   Demucs (music_source_separation), ClearerVoice MossFormer2 (speech_enhance),
#                 Silero VAD (vad_keep_speech) -- tools/extra_ml_tools.py
#   extra_tools2  VoiceFixer (speech_restore_voicefixer), nara_wpe (dereverb_wpe)
#   sep_hybrid    extract_target / remove_target backend: Mel-Band RoFormer vocals + TIGER-DnR
#                 (tools/extract_remove_target_hybrid.py). Code + weights go to <env>/sep_hybrid_assets.
#                 sam_audio is no longer used by any active tool.
#
# Version notes:
#   deepfilternet 0.5.6 imports torchaudio.backend.common (removed in torchaudio 2.1) -> torch 2.0.1.
#   audiosr 0.0.7 pins old numpy/librosa/transformers                         -> torch 2.0.1, py3.10.
#   sam_audio needs python >= 3.11 and a recent torch/torchaudio/torchcodec.
set -e
source "$(dirname "$0")/../local_env.sh"
ENVS="${DATA_ROOT}/conda_envs"
CONDA=~/anaconda3/bin/conda
TORCH20=(torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118)
COMMON=(soundfile tqdm scipy)

make_env() {  # make_env <name> <python>
    [ -x "${ENVS}/$1/bin/python" ] || "${CONDA}" create -y -q -p "${ENVS}/$1" "python=$2"
}

build_deepfilternet() {
    make_env deepfilternet 3.10
    local P="${ENVS}/deepfilternet/bin/python"
    $P -m pip install "${TORCH20[@]}"
    $P -m pip install deepfilternet==0.5.6 "numpy<2" librosa "${COMMON[@]}"
}

build_audiosr() {
    make_env audiosr 3.10
    local P="${ENVS}/audiosr/bin/python"
    $P -m pip install "${TORCH20[@]}"
    $P -m pip install audiosr==0.0.7 "${COMMON[@]}"
    # audiosr pulls a PyPI torchvision built for a different CUDA than torch 2.0.1+cu118, and
    # librosa 0.9.2 (pinned by audiosr) imports pkg_resources, gone from new setuptools.
    $P -m pip install --force-reinstall --no-deps torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
    $P -m pip install "setuptools<70" matplotlib   # audiosr imports matplotlib but does not declare it
}

build_sam_audio() {
    make_env sam_audio 3.11
    local P="${ENVS}/sam_audio/bin/python"
    $P -m pip install torch torchaudio torchvision torchcodec
    $P -m pip install "git+https://github.com/facebookresearch/sam-audio.git" librosa "${COMMON[@]}"
    # sam_audio's ModelHubMixin._from_pretrained still takes proxies/resume_download, which
    # huggingface_hub >= 1.0 no longer passes; transformers 5 requires hub >= 1.0.
    $P -m pip install "huggingface_hub<1.0" "transformers>=4.54,<5"
}

build_extra_tools() {
    make_env extra_tools 3.10
    local P="${ENVS}/extra_tools/bin/python"
    $P -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
    $P -m pip install demucs clearvoice silero-vad soundfile librosa tqdm "numpy<2"
}

build_extra_tools2() {
    make_env extra_tools2 3.10
    local P="${ENVS}/extra_tools2/bin/python"
    # VoiceFixer downloads its weights to ~/.cache/voicefixer (hard-coded) on first import;
    # point that at the data disk first so they don't land on the system disk.
    mkdir -p "${DATA_ROOT}/models/extra_tools/voicefixer" ~/.cache
    [ -e ~/.cache/voicefixer ] || ln -s "${DATA_ROOT}/models/extra_tools/voicefixer" ~/.cache/voicefixer
    $P -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
    $P -m pip install voicefixer nara_wpe soundfile tqdm
}

build_sep_hybrid() {
    make_env sep_hybrid 3.10
    local E="${ENVS}/sep_hybrid" P="${ENVS}/sep_hybrid/bin/python"
    local A="${E}/sep_hybrid_assets"
    $P -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
    $P -m pip install "numpy<2" soundfile librosa tqdm scipy ml_collections omegaconf beartype \
        einops rotary-embedding-torch==0.8.3 "huggingface_hub<1.0" torch-complex==0.4.4 \
        pytorch-lightning==2.0.2 torchmetrics==1.6.0 fast_bss_eval==0.1.4 torch-mir-eval==0.4 \
        pesq pystoi hydra-core "typeguard==2.13.3" rich "transformers<4.48" pyyaml
    mkdir -p "${A}/weights/melband" "${A}/weights/tiger"
    # Pinned to the commits benchmarked in experiment_logs/2026-11-18_sep_bench_results.md.
    [ -d "${A}/mss" ] || git clone -q https://github.com/ZFTurbo/Music-Source-Separation-Training.git "${A}/mss"
    git -C "${A}/mss" checkout -q 1f700c386e0dd763fe0a57242bb9420dce987354
    [ -d "${A}/tiger" ] || git clone -q https://github.com/JusperLee/TIGER.git "${A}/tiger"
    git -C "${A}/tiger" checkout -q 9f18d4a10a7137e1ce8052cfb62215179f1287b6
    # torch 2.4's sdpa_kernel has no set_priority kwarg (added in 2.5).
    sed -i 's/sdpa_kernel(INFERENCE_SDPA_BACKENDS, set_priority=True)/sdpa_kernel(INFERENCE_SDPA_BACKENDS)/' \
        "${A}/mss/models/bs_roformer/attend.py"
    local W="${A}/weights/melband"
    [ -s "${W}/MelBandRoformer.ckpt" ] || curl -sSL -o "${W}/MelBandRoformer.ckpt" \
        https://huggingface.co/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt
    [ -s "${W}/config.yaml" ] || cp "${A}/mss/configs/KimberleyJensen/config_vocals_mel_band_roformer_kj.yaml" "${W}/config.yaml"
    # TIGER-DnR weights are fetched from the HF hub into weights/tiger on first use; prefetch:
    (cd "${A}/tiger" && CUDA_VISIBLE_DEVICES= $P -c "import look2hear.models as m; m.TIGERDNR.from_pretrained('JusperLee/TIGER-DnR', cache_dir='${A}/weights/tiger')")
}

targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=(deepfilternet audiosr sam_audio extra_tools extra_tools2 sep_hybrid)
for t in "${targets[@]}"; do
    echo "=== building ${t}"
    "build_${t}"
    echo "=== ${t} done"
done
