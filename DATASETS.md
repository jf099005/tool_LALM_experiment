# 資料集清單（在新電腦上配置用）

整理日期：2026-12-24。大小為本機實測或 Hugging Face（HF）repo 的檔案總和。
以下路徑都以 `$DATA_ROOT/datasets/` 為根目錄，另外標明者除外。

## 1. 總覽

「需要」欄：**主線** = stage 2 資料生成與 UQ；其餘依用途選擇下載。

| 資料集 | 用途 | 需要 | 來源 | 下載大小 | 存放位置 |
|---|---|---|---|---|---|
| AudioMCQ（題目） | stage 2 / 3 題庫 | **主線** | HF `inclusionAI/AudioMCQ` | 1.1 GB | `AudioMCQ/datasets/*.jsonl` |
| Clotho v2.1（音檔） | AudioMCQ-Clotho 的音檔 | **主線** | HF `gijs/clotho` | 4.2 GB（解開後再加 4 GB） | `Clotho/parquet/` → `Clotho/audio/` |
| AudioCaps v2.0（音檔） | AudioMCQ-AudioCaps 的音檔 | **主線** | HF `Zhaowc/AudioCaps` | 58.6 GB（解開後再加約 62 GB） | `AudioCaps/raw/` → `AudioCaps/audio/` |
| MMAU test-mini | 評測（1,000 題） | 評測 | HF `gamma-lab-umd/MMAU-test-mini` + GitHub `Sakshi113/MMAU` | 1.2 GB（解開後再加 1.7 GB） | `MMAU/` |
| MMAR | 評測（1,000 題） | 評測 | HF `BoJack/MMAR` | 3.0 GB（解開後再加 3.5 GB） | `MMAR/` |
| ESC-50 | `noise_restore/` 的噪音來源 | 噪音實驗 | GitHub `karolpiczak/ESC-50` | 0.65 GB（含解壓 1.5 GB） | `$DATA_ROOT/sep_bench/raw/esc50/ESC-50-master/` |
| AudioSet 20k + ontology | stage 1 SFT、tool-use benchmark、stage 3 | stage 1 / 3 | 見 §4 | 視來源而定 | `audioset_20k/` |
| CompA-R（音檔） | AudioMCQ-CompA-R 的音檔，stage 3 | stage 3 | 見 §4 | 約 32 GB（僅 train） | `CompA_R/` |
| DCASE 2025 Task 5 | stage 3 訓練 | stage 3 | HF `gijs/dcase2025-audio-qa` | train 約 11 GB（解開後再加 15 GB） | `dcase2025-audio-qa-parquet/` → `2025_DCASE_AudioQA_Official/` |
| VCTK | stage 1 / 2 的可選來源（`--sources vctk`） | 可選，預設不使用 | Edinburgh DataShare（<https://datashare.ed.ac.uk/handle/10283/3443>） | – | `VCTK/wav48_silence_trimmed/` |
| LibriSpeech test-clean | 音源分離 benchmark（2026-11-18，腳本已移除） | 僅重現時 | OpenSLR 12 | 0.35 GB | `$DATA_ROOT/sep_bench/raw/librispeech/` |
| MUSDB18 7 秒版 | 同上 | 僅重現時 | Python 套件 `musdb` | 0.16 GB | `$DATA_ROOT/sep_bench/raw/musdb/7s/` |

> **MMAU 與 MMAR 只能用於評測，不可用於訓練。**

沒有使用：MMAU-Pro（cluster 上只有音檔、沒有題目檔），以及 AudioMCQ 的 MusicCaps / LP-MusicCaps-MTT / SpeechCraft / TACOS
（目前的程式沒有用到其音檔）。

**主線 + 評測 + ESC-50** 約需 145 GB；解開後刪除壓縮檔與 parquet，約剩 75 GB。

## 2. 路徑設定

```bash
export DATA_ROOT=/path/to/LALM_UQ      # 換成新電腦的位置
mkdir -p "$DATA_ROOT/datasets"
source local_env.sh                    # 已設定 DATA_ROOT 時不會再自動尋找資料碟
export STAGE3_WORK_DIR=$DATA_ROOT/datasets   # build_mcq_dataset.py 的預設路徑改到這裡（原為 /work/u1501463）
```

- `local_env.sh` 的自動尋找只適用於原本的 PC，新電腦要先自行 `export DATA_ROOT`。
- `$PY` 指向 `$DATA_ROOT/conda_envs/lalm_uq/bin/python`，環境建立方式見 `README.md` §2。
- stage 1 的 `gen_1st_stage_data/build_dataset.py` 把 `/work/u1501463/...` 寫死為 `DEFAULT_AUDIOSET_DIR`、`DEFAULT_VCTK_DIR`，需要直接改程式。
- stage 2 的 `gen_2nd_2_data/build_dataset.py` 可用環境變數覆寫：`AUDIOMCQ_DIR`、`CLOTHO_AUDIO_DIR`、`AUDIOCAPS_AUDIO_DIR`、
  `COMPA_R_TRAIN_AUDIO_DIR`、`COMPA_R_TEST_AUDIO_DIR`、`AUDIOSET_AUDIO_DIR`、`VCTK_AUDIO_DIR`。

## 3. 下載步驟

`hf` 指令來自 `huggingface_hub[cli]`。本節的 HF repo 都不需要申請授權。指令從 repo 根目錄執行，中斷後可重跑。

```bash
D=$DATA_ROOT/datasets
```

### 3.1 主線：AudioMCQ + Clotho + AudioCaps

```bash
hf download inclusionAI/AudioMCQ --repo-type dataset --include "datasets/*.jsonl" --local-dir "$D/AudioMCQ"
hf download gijs/clotho          --repo-type dataset --local-dir "$D/Clotho/parquet"
hf download Zhaowc/AudioCaps     --repo-type dataset --local-dir "$D/AudioCaps/raw"

# 解成 AudioMCQ 使用的檔名
$PY tool_use_training/stage3_mcq_rl/prepare_audiomcq_audio.py \
    --audiomcq-dir "$D/AudioMCQ/datasets" \
    --clotho-parquet-dir "$D/Clotho/parquet/data" --clotho-out "$D/Clotho/audio" \
    --audiocaps-tar-dir "$D/AudioCaps/raw" --audiocaps-out "$D/AudioCaps/audio"

# 建立 94k 題目池
$PY tool_use_training/stage3_mcq_rl/build_mcq_dataset.py --format uq --output-dir "$D/audiomcq_all_94k" \
    --compa-r-n 0 --dcase-n 0 --audioset-n 0 --clotho-n -1 --audiocaps-n -1 \
    --audiomcq-contribution all --audiomcq-dir "$D/AudioMCQ/datasets" \
    --clotho-audio-dir "$D/Clotho/audio" --audiocaps-audio-dir "$D/AudioCaps/audio"
```

### 3.2 評測：MMAU test-mini、MMAR

```bash
mkdir -p "$D/MMAU" "$D/MMAR"
hf download gamma-lab-umd/MMAU-test-mini test_mini.parquet --repo-type dataset --local-dir "$D/MMAU"
# 題目 json 不在 HF repo 中，要從 GitHub 下載
curl -L -o "$D/MMAU/mmau-test-mini.json" https://raw.githubusercontent.com/Sakshi113/MMAU/main/mmau-test-mini.json

hf download BoJack/MMAR MMAR-meta.json mmar-audio.tar.gz --repo-type dataset --local-dir "$D/MMAR"
tar -xzf "$D/MMAR/mmar-audio.tar.gz" -C "$D/MMAR"      # 產生 MMAR/audio/
```

MMAU 的 wav 會在第一次執行 `uq/build_benchmark_tool_input.py`、`noise_restore/build.py` 或 `build_mcq_dataset.py`（沒加 `--skip-eval`、verl 格式）時，
自動從 parquet 解到 `MMAU/test-mini-audios/`。

### 3.3 噪音實驗：ESC-50

```bash
E=$DATA_ROOT/sep_bench/raw/esc50; mkdir -p "$E"
curl -L -o "$E/esc50.zip" https://github.com/karolpiczak/ESC-50/archive/master.zip
unzip -q "$E/esc50.zip" -d "$E"                        # 產生 ESC-50-master/{audio,meta}
```

### 3.4 stage 3：DCASE 2025 Task 5

官方 repo `PeacefulData/2025_DCASE_AudioQA_Official` 需要登入並取得授權；本機用的是不需授權的鏡像 `gijs/dcase2025-audio-qa`。
題目清單 `tool_use_training/stage3_mcq_rl/dcase_7481.json` 已在 git 中。

```bash
hf download gijs/dcase2025-audio-qa --repo-type dataset --include "data/train-*" --local-dir "$D/dcase2025-audio-qa-parquet"

# 解壓腳本已從工作樹移除，從 git 取回
git show 37d556b:tool_use_training/gen_2nd_2_data/prepare_dcase_audio.py > /tmp/prepare_dcase_audio.py
$PY /tmp/prepare_dcase_audio.py \
    --parquet-dir "$D/dcase2025-audio-qa-parquet/data" --audio-root "$D/2025_DCASE_AudioQA_Official" \
    --qa-json tool_use_training/stage3_mcq_rl/dcase_7481.json --output-json "$D/dcase_7481_local.json"

# build_mcq_dataset.py 找的是 DCASE_2025_task5/train
mkdir -p "$D/DCASE_2025_task5"
ln -s "$D/2025_DCASE_AudioQA_Official/local_audio_path/train" "$D/DCASE_2025_task5/train"
```

## 4. 來源需要確認的資料集

AudioSet 20k 和 CompA-R 只存在 cluster 的 `/work/u1501463/`，本機沒有，repo 也**沒有記錄當初的下載來源**。
要與先前的實驗一致，建議直接從 cluster 複製：

```bash
rsync -avP u1501463@nano5.nchc.org.tw:/work/u1501463/audioset_20k "$D/"
rsync -avP u1501463@nano5.nchc.org.tw:/work/u1501463/CompA_R      "$D/"
```

若要重新下載，以下是可能的公開來源，**未驗證與 cluster 上的內容相同**：

| 資料集 | 可能來源 | 程式要求的格式 |
|---|---|---|
| AudioSet 20k | HF `confit/audioset-20k-wds`（25 GB）、`11hu83/audioset20k`（66 GB）；兩者都是 tar，需自行轉檔 | `audioset_20k/20k/train/<id>.wav` 與同名 `<id>.json`（含 `label` 名稱清單） |
| AudioSet ontology | <https://raw.githubusercontent.com/audioset/ontology/master/ontology.json> | `audioset_20k/ontology.json` |
| CompA-R | AudioMCQ README 列出的 [Google Drive](https://drive.google.com/drive/folders/1W8ZtlhXNZ2IdVcKWsQpLD4jVw98brYDM)、HF `PinnHe/CompA-R-Backup`（32 GB，只有 train） | `CompA_R/compa_r_train_audios-mp3/`、`CompA_R/compa_r_test_audios-mp3/`，檔名（不含副檔名）須與 AudioMCQ 的 `audio_path` 相同 |

## 5. 自行產生的資料集

這些無法從網路下載，只能從舊電腦複製或重新產生。

| 資料集 | 大小 | 內容 |
|---|---|---|
| `audiomcq_all_94k` | 67 MB | 94,310 題題目池（只有 json），由 §3.1 重建 |
| `audiomcq_strong_50k` | 36 MB | 只含 strong 的 50k 題目 |
| `audiomcq_strong_50k_tool_applied_ml40` | 64 GB | 50k 題 + 隨機工具，由 `gen_2nd_2_data/run_local.sh` 產生 |
| `audiomcq_strong_50k_tool_applied_ml40_gated` | 26 GB | **目前的主要資料集**，ML 工具由 LLM gate 挑選。**音檔有一部分在上一列的目錄，兩個都要有** |
| `bench_tools/{mmau,mmar}_k4` | 12 GB | MMAU / MMAR 每題套 4 種工具（`K=4 uq/run_benchmarks_local.sh`） |
| `audiomcq500k` | 90 GB | 舊的 500k 實驗，腳本已移除 |
| `$DATA_ROOT/exports/audiomcq50k_gated_random1k_s0` | 1.2 GB | 隨機 1k 子集，cluster bf16 驗證用 |
| `/work/u1501463/stage1_full_toolset`（cluster） | – | stage 1 SFT 資料，由 `gen_1st_stage_data/run.sbatch` 產生 |
| `/work/u1501463/tool_use_benchmark_audio`（cluster） | – | tool-use benchmark 的音檔（題目為 `testing_tool_use_benchmark/benchmark.json`） |

**這些 json 裡存的是絕對路徑**，複製後若 `$DATA_ROOT` 不同就會找不到音檔。
複製主要資料集時，用 `uq/prepare_dataset_upload.py` 改寫路徑，並只列出實際用到的音檔（在舊電腦的 repo 根目錄執行）：

```bash
source local_env.sh
NAME=audiomcq_strong_50k_tool_applied_ml40_gated
NEW_ROOT=/path/to/LALM_UQ              # 新電腦的 DATA_ROOT
DEST=user@new-host
STAGE=$DATA_ROOT/upload_staging/$NAME
mkdir -p "$STAGE"

$PY uq/prepare_dataset_upload.py --dataset "$DATA_ROOT/datasets/$NAME" --data_root "$DATA_ROOT" \
    --remote_root "$NEW_ROOT" --staging "$STAGE" --file_list "$STAGE.files"
ssh "$DEST" "mkdir -p '$NEW_ROOT/datasets/$NAME'"
rsync -avP --files-from="$STAGE.files" "$DATA_ROOT/" "$DEST:$NEW_ROOT/"      # 音檔
rsync -avP "$STAGE/" "$DEST:$NEW_ROOT/datasets/$NAME/"                       # 改寫過路徑的 json
```

## 6. 檢查

| 位置 | 應有數量 |
|---|---|
| `AudioMCQ/datasets/AudioMCQ_Clotho.jsonl` | 3,801 行 |
| `AudioMCQ/datasets/AudioMCQ_AudioCaps.jsonl` | 90,549 行 |
| `AudioMCQ/datasets/AudioMCQ_CompA-R.jsonl` | 197,218 行 |
| `Clotho/audio/` | 5,925 個檔案 |
| `AudioCaps/audio/` | 90,549 個檔案 |
| `audiomcq_all_94k/uq_subset.json` | 94,310 題（strong 51,907、weak 42,403） |
| `MMAU/test-mini-audios/` | 1,000 個檔案 |
| `2025_DCASE_AudioQA_Official/local_audio_path/train/` | 7,968 個檔案（`dcase_7481.json` 用到其中 7,228 個） |

本機使用的 HF 版本（要完全重現時加 `--revision`）。2026-12-24 檢查時，這些就是各 repo 的最新版本：

| repo | revision |
|---|---|
| `inclusionAI/AudioMCQ` | `d1784ae171ea44353f7484916bd32f1b71ea0d0b`（Clotho、AudioCaps 兩檔當初從 `7ab9df0…` 下載，內容相同） |
| `gijs/clotho` | `93be4f14a2d662389bb30c324781d2b489b583fd` |
| `Zhaowc/AudioCaps` | `26196ea30edb6070b025a5c748e2648eb07daae9` |
| `gamma-lab-umd/MMAU-test-mini` | `ccd9696c0111ea7060827598f310558df0b71b0a` |
| `BoJack/MMAR` | `3bd051123480e80d273ae9e8e9f1653f49010ac7` |
| `gijs/dcase2025-audio-qa` | `cf9eef525f7354c90f3f2bf5b97e437be88acf29` |
