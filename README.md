# tool_LALM_experiment

研究 audio-LLM（LALM）在「音訊被工具處理過」之後的表現與不確定性（UQ）：
同一道音訊選擇題，分別用**原始音訊（original）**與**套用工具後的音訊（tool_applied）**作答，
比較正確率與 UQ 指標（predictive entropy、length-normalized entropy、discrete semantic entropy、P(True)）。

以 **stage 2** 為主：`tool_use_training/gen_2nd_2_data/` 產生成對資料，`uq/` 用 Qwen3-Omni 評估。
本文件說明**本機（RTX 4070 12 GB、32 GB RAM）**上的操作；cluster（nano5）端見
[`uq/QWEN3_UQ_BENCHMARK.md`](uq/QWEN3_UQ_BENCHMARK.md)。

---

## 目錄

1. [環境與路徑](#1-環境與路徑)
2. [從零建立環境](#2-從零建立環境)
3. [資料準備](#3-資料準備)
4. [建立 tool-applied dataset](#4-建立-tool-applied-dataset)
5. [Qwen3-Omni UQ](#5-qwen3-omni-uq)
6. [程式與資料位置一覽](#6-程式與資料位置一覽)
7. [常見問題](#7-常見問題)

---

## 1. 環境與路徑

所有大型檔案（conda 環境、快取、資料集、model、結果）都放在**資料碟** `/dev/sda4`（NTFS），
不放系統碟（系統碟幾乎已滿）。資料碟由桌面自動掛載，掛載名稱會隨開機順序變動
（`新增磁碟區`、`新增磁碟區3` …），所以一律透過 `local_env.sh` 自動尋找：

```bash
cd /mnt/20F408ADF408876E/tool_LALM_experiment
source local_env.sh          # 每個新的 shell 都要先執行
echo $DATA_ROOT              # 例：/media/jf099005-u/新增磁碟區/LALM_UQ
```

若出現 `data disk not mounted`，先掛載資料碟：

```bash
udisksctl mount -b /dev/sda4
```

`local_env.sh` 設定的主要變數：

| 變數 | 內容 |
|---|---|
| `DATA_ROOT` | 資料碟上的工作根目錄 `.../LALM_UQ` |
| `PY` | 主環境 `lalm_uq` 的 python（vLLM 0.10.1.1） |
| `HF_HOME` / `PIP_CACHE_DIR` / `CONDA_PKGS_DIRS` / `TMPDIR` / `VLLM_CACHE_ROOT` … | 全部指向資料碟 |
| `HF_TOKEN_PATH` | `~/.cache/huggingface/token`（gated model 需要，例如 SAM-Audio） |

> 執行 Python 一律用 `$PY`（或 `$PY -m ...`），不要用 pip 安裝出來的指令捷徑（它們的 shebang
> 可能指向舊的掛載路徑）。

---

## 2. 從零建立環境

### 2.1 主環境 `lalm_uq`（UQ、資料處理）

```bash
source local_env.sh
~/anaconda3/bin/conda create -y -p "$DATA_ROOT/conda_envs/lalm_uq" python=3.11
$PY -m pip install "vllm==0.10.1.1" "transformers==4.55.4" \
    librosa soundfile scipy pyarrow pandas tqdm matplotlib "huggingface_hub[cli]"
```

- transformers 必須 < 5（5.x 與 vLLM 0.10.1 不相容）。

### 2.2 UQ 用的 model

本機用量化的 Qwen3-Omni（llama.cpp IQ2_M）：GGUF 在 `$DATA_ROOT/models/Qwen3-Omni-30B-A3B-Instruct-GGUF/`，
`llama-server` 在 `$DATA_ROOT/llama.cpp/build/bin`。檔名、大小與版本見 `experiment_logs/2026-12-23_qwen3_tool_context_uq.md` §4。

### 2.3 ML 工具的環境

每個 ML 工具跑在自己的 conda 環境，由 `tools/heavy_tool_server.py` 以常駐 server 呼叫，
不會 import 進主環境：

```bash
tools/setup_local_heavy_envs.sh                       # 全部建立
tools/setup_local_heavy_envs.sh sep_hybrid extra_tools # 只建立指定的
```

| 環境 | 工具（tool 名稱） | 備註 |
|---|---|---|
| `deepfilternet` | DeepFilterNet（`human_voice_enhance`） | torch 2.0.1 |
| `audiosr` | AudioSR（`super_resolution`） | torch 2.0.1 |
| `sep_hybrid` | Mel-Band RoFormer + TIGER-DnR（`extract_target`、`remove_target`） | 2026-11-18 起取代 SAM-Audio |
| `extra_tools` | Demucs（`music_source_separation`）、ClearerVoice MossFormer2（`speech_enhance`）、Silero VAD（`vad_keep_speech`） | 不需授權 |
| `extra_tools2` | VoiceFixer（`speech_restore_voicefixer`）、WPE（`dereverb_wpe`） | 不需授權；VoiceFixer 權重會導向資料碟 |

輕量工具（`clipping`、`denoise`、`pitch_shift`、`time_stretch`、`trim_silence`、
`amplitude_normalize`、`loudness_normalize`、`remove_dc_offset`、`spectral_normalize`、
`pre_emphasis`）直接在主環境中執行。

---

## 3. 資料準備

### 3.1 AudioMCQ（Clotho + AudioCaps）—— 主要題庫

| 資料 | 來源 | 存放位置 |
|---|---|---|
| 題目 jsonl | HF `inclusionAI/AudioMCQ`（`AudioMCQ_Clotho.jsonl`、`AudioMCQ_AudioCaps.jsonl`） | `$DATA_ROOT/datasets/AudioMCQ/datasets/` |
| Clotho v2.1 音檔 | HF `gijs/clotho`（parquet） | `$DATA_ROOT/datasets/Clotho/` |
| AudioCaps v2.0 音檔 | HF `Zhaowc/AudioCaps`（tar.gz 分片） | `$DATA_ROOT/datasets/AudioCaps/` |

下載完成後，把音檔解成 AudioMCQ 使用的檔名：

```bash
cd tool_use_training/stage3_mcq_rl
D=$DATA_ROOT/datasets
$PY prepare_audiomcq_audio.py --audiomcq-dir "$D/AudioMCQ/datasets" \
    --clotho-parquet-dir "$D/Clotho/parquet/data" --clotho-out "$D/Clotho/audio" \
    --audiocaps-tar-dir "$D/AudioCaps/raw" --audiocaps-out "$D/AudioCaps/audio"
```

建立題目池（UQ 格式的 `uq_subset.json`）：

```bash
$PY build_mcq_dataset.py --format uq --output-dir "$D/audiomcq_all_94k" \
    --compa-r-n 0 --dcase-n 0 --audioset-n 0 --clotho-n -1 --audiocaps-n -1 \
    --audiomcq-contribution all --audiomcq-dir "$D/AudioMCQ/datasets" \
    --clotho-audio-dir "$D/Clotho/audio" --audiocaps-audio-dir "$D/AudioCaps/audio"
```

- `--audiomcq-contribution strong|weak|all`：AudioMCQ 的 audio-contribution 標記
  （strong = 必須聽音訊才能作答）。目前的題目池（94,310 題）用 `all`；先前的 50k 實驗只用 `strong`。
- `--total-n N` 可限制題數（例如 `--total-n 50000`）。

### 3.2 一次執行

`tool_use_training/gen_2nd_2_data/run_local.sh` 把 3.1 與第 4 節串起來（音檔 → 題目 → 套工具），每步可中斷續跑：

```bash
cd tool_use_training/gen_2nd_2_data
./run_local.sh                                   # 50k strong
TOTAL_N=10000 CONTRIBUTION=all ./run_local.sh
STEPS="tools" ./run_local.sh                     # 只跑其中幾步：audio mcq tools
```

---

## 4. 建立 tool-applied dataset

核心程式：`tool_use_training/gen_2nd_2_data/build_dataset.py`。對每一題套用工具，輸出：

```
<output-dir>/original_subset.json        原始音訊的題目清單
<output-dir>/tool_applied_subset.json    套用工具後的題目清單（同 id、同順序）
<output-dir>/manifest.json               每題用了哪個工具、參數、輸出路徑
<output-dir>/tool_applied/<id>/tool_applied.wav
```

### 4.1 工具設定檔（`tool_use_training/gen_2nd_2_data/`）

| 檔案 | 內容 |
|---|---|
| `tool_config.json` | cluster 設定（14 個工具、cluster 的 env 路徑；env 不存在的 ML 工具會自動略過） |
| `tool_config_local_ml.json` | 輕量工具 + 4 個 ML 工具，`heavy_tool_probability: 0.4`（ML 工具共佔 40%） |

每個工具的參數範圍寫在設定檔的 `params` 裡（`choice` / `uniform` / `randint` / `fixed`）。

### 4.2 執行

```bash
$PY tool_use_training/gen_2nd_2_data/build_dataset.py \
    --tool-config tool_use_training/gen_2nd_2_data/tool_config_local_ml.json \
    --input-json "$DATA_ROOT/datasets/audiomcq_all_94k/uq_subset.json" \
    --num-samples 1000 --min-tools 1 --max-tools 1 --seed 0 \
    --workers 12 --output-dir "$DATA_ROOT/datasets/my_set"
```

常用選項：

| 選項 | 作用 |
|---|---|
| `--workers N` | 多行程（建議 12）。ML 工具會**分階段**執行：先跑輕量工具，再依序每個 ML 環境各起一個常駐 server，避免多個 model 同時佔用 GPU |
| `--no-copy-original` | original 直接指向原始資料集的音檔，不複製（省一半空間） |
| `--only-ids ids.json` | 只重建指定 id（同一個指令加上這個選項與新的 `--output-dir`，參數會與原本相同） |
| `--max-attempts-per-sample N` | 失敗重試次數 |
| `--resume / --no-resume` | 預設可中斷續跑 |

題目若帶有 `force_tools: ["工具名"]` 欄位，就固定用該工具（參數仍隨機抽），
參數也可用 `force_params` 指定。`plan_gated_ml_tools.py`（LLM gate 挑選 ML 工具）就是用這個方式；
規劃、建置後用 `merge_gated_dataset.py` 與隨機工具的部分合併成目前的 50k 資料集（指令見實驗日誌 §3）。

### 4.3 新增工具

在 `tools/` 實作一個 `Tool` 子類別 → 在 `tools/_tool_table.py` 與 `tool_use_training/gen_2nd_2_data/tool_appliers.py`
（`APPLIERS`、`_HEAVY_TOOLS_REQUIRING_OUTPUT_PATH`）註冊 → 在 `tool_config*.json` 加入工具與其 `env`。
若也要給 agent / stage 1 / stage 3 使用，另外在 `tools/tools_registry.py` 加 `@register`。

---

## 5. Qwen3-Omni UQ

`uq/qwen3_uq_benchmark.py`：對同一組題目，分別用 original（不用 tool）與 tool 這一側跑 Qwen3-Omni，
輸出每題結果與 summary（正確率提升、confusion、各 UQ 指標的平均變化、各工具統計）。

### 5.1 三種 tool context（`--context`，prompt 定義在 `uq/tool_context.py`）

| `CONTEXT` | tool 這一側給模型看的內容 |
|---|---|
| `tool_only`（預設） | 1. 只有套用工具後的音訊（原本的實驗，prompt 與先前完全相同） |
| `before_after` | 2. 原始音訊 + 套用後的音訊：`Original audio: <a>` / ``After applying the tool `pitch_shift` (工具說明) with parameters {...} to the original audio, the audio is: <a>`` |
| `agent` | 3. 同 2 的兩段音訊，但放進本專案 tool-calling agent 的對話格式：system turn 為 stage-1/3 的 `# Tools` 工具清單、user turn 為題目與 `Input audio: <audio_0><a>`、assistant 的 `<tool_call>`、tool turn `Output of step 1: <audio_1><a>`，最後再加一個 user turn「Now answer the question ...」（沒有這句時 base model 16/16 會繼續呼叫工具而不作答） |

- original 這一側在三種 context 中都相同（只給原始音訊），同一個 `OUTPUT_DIR` 只算一次、三者共用。
- 三種 context 的題目與作答要求文字完全相同，P(True) 也在同一個 context 下詢問，所以正確率與 UQ 指標可直接比較。
- 2、3 需要 `manifest.json`（每題用了哪個工具與參數）；`agent` 只支援單一工具（50k 資料集皆為單一工具）。
- 結果檔：`<tag>_original_…json`（共用）、`<tag>_tool_applied_…json`（1）、`<tag>_tool_applied_before_after_…json`（2）、
  `<tag>_tool_applied_agent_…json`（3）；summary 為 `<tag>_summary.json`、`<tag>_before_after_summary.json`、`<tag>_agent_summary.json`。
  `agent` 的 summary 另外記錄模型在 tool 這一側沒有作答、又輸出 `<tool_call>` 的題數（算答錯）。

### 5.2 本機執行

預設資料集：最新的 50k（`$DATA_ROOT/datasets/audiomcq_strong_50k_tool_applied_ml40_gated`），
預設輸出：`$DATA_ROOT/exp/qwen3_llamacpp/<資料集名稱>_<QUANT>[_limit<N>]/`。

```bash
CONTEXT=all uq/run_qwen3_llamacpp_local.sh service              # 1→2→3 依序跑（systemd 服務 qwen3-run，崩潰自動重啟續跑）
CONTEXT=before_after uq/run_qwen3_llamacpp_local.sh service     # 只跑其中一種
CONTEXT=all LIMIT=1000 uq/run_qwen3_llamacpp_local.sh service   # 只跑前 1000 題（自動使用獨立的輸出目錄）
uq/run_qwen3_llamacpp_local.sh status                           # 單次查看；不要用 watch / 迴圈輪詢
uq/run_qwen3_llamacpp_local.sh stop
```

- 每種 context 使用各自的 server 設定（`PARALLEL` / `CTX_PER_SLOT`）：`tool_only` 4 / 1536、`before_after` 4 / 1536、
  `agent` 2 / 4608（工具清單約 3k tokens），`NCMOE` 皆為 3（3 層 MoE 放 CPU）；可用環境變數覆寫。OOM 時調高 `NCMOE` 或設 `PARALLEL=1`。
- 其他環境變數：`QUANT`（預設 IQ2_M）、`SAMPLES`（預設 0 = 只算 greedy + P(True)）、`SUBSET_DIR`、`OUTPUT_DIR`。
- 重新產生 summary（不需 GPU）：`$PY uq/qwen3_uq_benchmark.py --subset_dir <SUBSET_DIR> --output_dir <OUTPUT_DIR> --model Qwen3-Omni-30B-A3B-Instruct-IQ2_M --context agent --summary_only`

### 5.3 隨機 1000 題子集（cluster bf16 驗證）

目前保留的實驗：從 50k 隨機抽 1,000 題（seed 0、不篩選），在 cluster 用 bf16 跑三種 context，並與本機 IQ2_M 的結果比較。

```bash
cd uq
$PY export_random_subset.py --subset-dir "$DATA_ROOT/datasets/audiomcq_strong_50k_tool_applied_ml40_gated" \
    --n 1000 --seed 0 --export-dir "$DATA_ROOT/exports/audiomcq50k_gated_random1k_s0" \
    --ref-dir "$DATA_ROOT/exp/qwen3_llamacpp/audiomcq_strong_50k_tool_applied_ml40_gated_IQ2_M"
./push_exports_to_nano5.sh audiomcq50k_gated_random1k_s0      # 需自己執行（cluster 密碼）
# cluster，在 uq/ 下：先 SMOKE=1 sbatch --time=00:30:00 qwen3_bf16_contexts.sbatch，再 sbatch qwen3_bf16_contexts.sbatch
```

---

## 6. 程式與資料位置一覽

| 位置 | 內容 |
|---|---|
| `local_env.sh`、`cluster_paths.sh` | 本機 / cluster 路徑設定（本機每次先 `source local_env.sh`） |
| `tool_use_training/gen_2nd_2_data/` | **stage 2 資料生成**：`build_dataset.py`（主程式）、`tool_appliers.py`、`tool_config*.json`、`run_local.sh` / `run.sh`、LLM gate（`llm_tool_gate.py`、`plan_gated_ml_tools.py`、`merge_gated_dataset.py`） |
| `uq/` | **stage 2 資料的評估**，見下表 |
| `tools/`、`interface/`、`official_system_prompt.py`、`tool_call_formats.py` | 共用函式庫：音訊工具（共用 helper 在 `tools/audio_utils.py`）、agent 協定、system prompt、tool-call 格式（見 `AGENT_TOOL_DESIGN.md`） |
| `tool_use_training/gen_1st_stage_data/`、`stage3_mcq_rl/`、`tool_use_RL_full/` | stage 1 SFT 資料、stage 3 RL（也負責 AudioMCQ 題庫）、較早的單輪 GRPO |
| `testing_tool_use_benchmark/` | tool-use benchmark |
| `experiment_logs/` | 實驗日誌 |
| `legacy/`、`prompts/`、`audio_edit/`、`generate/`、`gemini/`、`test/` | 早期 DCASE 時期的結果檔、資料生成與測試，已不維護 |

**`uq/`**

| 檔案 | 用途 |
|---|---|
| `qwen3_uq_benchmark.py`、`tool_context.py`、`result_io.py`、`uncertainty_quantification_tools/` | 主程式、三種 context 的 prompt、結果檔讀寫、UQ 指標 |
| `run_qwen3_llamacpp_local.sh`、`uq_progress.py` | 本機量化版執行與進度 |
| `export_random_subset.py`、`push_exports_to_nano5.sh`、`prepare_dataset_upload.py` | 抽子集、上傳到 cluster |
| `qwen3_bf16_contexts.sbatch`、`compare_quant_uq.py`、`QWEN3_UQ_BENCHMARK.md` | cluster bf16 執行、與量化版比較、說明 |

一次性的實驗腳本（Qwen2.5 UQ、500k 流程、門檻篩選、`experiments/`、`tool_selection/`、`legacy/*.py`）已於 2026-12-23 移除，
需要時從 git 取回：`git show 37d556b:<路徑>`。

**資料**（`$DATA_ROOT` 底下）：`conda_envs/`（環境）、`models/`、`hf_cache/`、`datasets/`（原始資料、題目池、各 dataset）、
`exp/`（UQ 結果）、`exports/`（匯出的題目組）、`logs/`（服務 log）。

---

## 7. 常見問題

| 狀況 | 處理 |
|---|---|
| `data disk not mounted` | `udisksctl mount -b /dev/sda4`，再用對應的 `... service` 指令續跑 |
| llama-server OOM / segfault | 桌面佔用的顯存過多；調高 `NCMOE` 或降低 `PARALLEL`（見 5.2） |
| 服務被 systemd-oomd 終止 | 看 `journalctl --user -u qwen3-run`；重跑同一指令會續跑 |
| 修改了正在執行的 `.sh` | **不要這樣做**：bash 是邊讀邊執行。先 `stop`，改完再 `service` |
| `.partial.jsonl` 是什麼 | 執行中的進度，完成後才合併成正式的 json；中斷後重跑會自動接續 |
