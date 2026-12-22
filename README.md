# tool_LALM_experiment

研究 audio-LLM（LALM）在「音訊被工具處理過」之後的表現與不確定性（UQ）：
同一道音訊選擇題，分別用**原始音訊（original）**與**套用工具後的音訊（tool_applied）**作答，
比較正確率與 UQ 指標（predictive entropy、length-normalized entropy、discrete semantic entropy、P(True)）。

本文件說明**本機（RTX 4070 12 GB、32 GB RAM）**上的完整操作方式。cluster（nano5）上的 Qwen3-Omni
實驗另見 [`uq/QWEN3_UQ_BENCHMARK.md`](uq/QWEN3_UQ_BENCHMARK.md)。

---

## 目錄

1. [環境與路徑](#1-環境與路徑)
2. [從零建立環境](#2-從零建立環境)
3. [資料準備](#3-資料準備)
4. [建立 tool-applied dataset](#4-建立-tool-applied-dataset)
5. [跑 UQ](#5-跑-uq)
6. [500k 分段流程](#6-500k-分段流程)
7. [新 ML 工具的小規模實驗](#7-新-ml-工具的小規模實驗)
8. [依 UQ 值篩選、分析與匯出](#8-依-uq-值篩選分析與匯出)（一次跑完整個流程：[8.4](#84-整個流程一次執行run_full_pipelinesh)）
9. [Qwen3-Omni](#9-qwen3-omni)
10. [程式與資料位置一覽](#10-程式與資料位置一覽)
11. [常見問題](#11-常見問題)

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
| `UQ_MODEL` | `$DATA_ROOT/models/Qwen2.5-Omni-3B` |
| `UQ_RESULT_DIR` | UQ 結果根目錄 `$DATA_ROOT/exp/eval_result` |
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

```bash
$PY -c "from huggingface_hub import snapshot_download; \
snapshot_download('Qwen/Qwen2.5-Omni-3B', local_dir='$DATA_ROOT/models/Qwen2.5-Omni-3B')"
```

Qwen2.5-Omni-7B（bf16 約 18 GB）放不進 12 GB 顯示卡，本機一律用 3B。

### 2.3 ML 工具的環境

每個 ML 工具跑在自己的 conda 環境，由 `tools/heavy_tool_server.py` 以常駐 server 呼叫，
不會 import 進主環境：

```bash
tools/setup_local_heavy_envs.sh                       # 全部建立
tools/setup_local_heavy_envs.sh sam_audio extra_tools # 只建立指定的
```

| 環境 | 工具（tool 名稱） | 備註 |
|---|---|---|
| `deepfilternet` | DeepFilterNet（`human_voice_enhance`） | torch 2.0.1 |
| `audiosr` | AudioSR（`super_resolution`） | torch 2.0.1；500k 起預設停用 |
| `sam_audio` | SAM-Audio large（`extract_target`、`remove_target`） | **需要 HF 登入**：`~/anaconda3/bin/huggingface-cli login`（帳號需取得 `facebook/sam-audio-large` 存取權） |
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

### 3.2 DCASE 2025 AudioQA（較早的實驗）

`tool_use_training/gen_2nd_2_data/run_local.sh` 會從 HF `gijs/dcase2025-audio-qa` 的 parquet
解出音檔並建立 `$DCASE_QA_JSON`。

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
| `tool_config.json` | cluster 原始設定（只有輕量工具） |
| `tool_config_local_ml.json` | 輕量工具 + 4 個 ML 工具，`heavy_tool_probability: 0.4`（ML 工具共佔 40%） |
| `tool_config_local_ml_nosr.json` | 同上，但停用 `super_resolution`（500k 使用） |
| `tool_config_extra_ml.json` | 只有 5 個新 ML 工具（第 7 節的實驗使用） |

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
`plan_tool_variants.py` 就是用這個方式讓同一題的不同版本使用不同工具。

---

## 5. 跑 UQ

主程式：`uq/qwen25_with_tool_chain_evaluation.py`（Qwen2.5-Omni，vLLM）。對每題輸出：
greedy 答案與正確與否、10 次 T=1.0 抽樣、各種 entropy、P(True)。

### 5.1 單一題目清單

```bash
$PY uq/qwen25_with_tool_chain_evaluation.py \
    --subset_path my_set/tool_applied_subset.json --output_path results/my_uq.json \
    --model "$UQ_MODEL" --compute_uncertainty --uq_num_samples 10 --uq_sample_temperature 1.0 \
    --quantization fp8 --batch_size 32 --max_num_seqs 96 --max_num_batched_tokens 4096 \
    --gpu_memory_utilization 0.82 --max_model_len 4096 --max_audios_per_prompt 1
```

- 輸出檔名會自動加上 `_no_tool_chain_results.json`。
- 執行中的進度寫在 `<輸出檔>.partial.jsonl`，**隨時可中斷**；重跑同一指令會跳過已完成的題目（`--no-cont` 從頭開始）。
- `--paired_subset_path B.json --paired_output_path B_out.json`：同時跑兩份清單（例如 original 與 tool_applied），兩邊交錯處理、進度一致。

本機的建議設定（RTX 4070 12 GB）：

| 設定 | 速度 | 說明 |
|---|---|---|
| bf16：`--batch_size 16 --max_num_seqs 32 --gpu_memory_utilization 0.90` | 約 2.0 題/秒 | 50k 實驗使用 |
| **FP8：`--quantization fp8 --batch_size 32 --max_num_seqs 96 --max_num_batched_tokens 4096 --gpu_memory_utilization 0.82`** | 約 3.2 題/秒 | 500k 與新工具實驗使用。與 bf16 相比選到同一選項 97.5%，P(True) 平均略高約 0.013 → **兩種設定的結果不要混用** |

- `--gpu_memory_utilization` 不要設太高：桌面程式佔用 0.6–1 GB 顯存時，0.86 以上會在 sampler 暖機時 OOM。
- `--kv_cache_dtype fp8` 會讓 vLLM 0.10.1 退回 V0 引擎而 OOM，不要使用。

### 5.2 成對執行（original + tool_applied）

```bash
SUBSET_DIR=$DATA_ROOT/datasets/my_set RUN_TAG=my_set uq/run_UQ_for_stage2_local.sh
```

可用環境變數覆寫：`MODEL`、`BATCH_SIZE`、`GPU_MEM_UTIL`、`MAX_MODEL_LEN`、`PAIRED=0`（改為依序跑）、`FRESH=1`（從頭開始）。

### 5.3 長時間執行：用 systemd 服務（建議）

```bash
uq/run_uq_service.sh start            # 啟動（OOM / 崩潰後 60 秒自動重啟並續跑）
uq/run_uq_service.sh status           # 狀態、重啟次數、進度
uq/run_uq_service.sh log              # 即時 log
uq/run_uq_service.sh stop             # 停止（不會自動重啟）
STEPS="tools uq" uq/run_uq_service.sh start   # 連同建立 dataset 一起跑（stage3_mcq_rl/run_local_uq.sh）
```

以 systemd 服務執行的好處：記憶體不足時只會終止這個服務並自動重啟，不會把終端機或其他程式一起關掉。

---

## 6. 500k 分段流程

`uq/run_500k_pipeline.sh`：用題目池的 94,310 題，每題重複套用 5–6 種**不同**工具
（排除該題在 50k 實驗已用過的工具，停用 `super_resolution`），共 500,000 筆，分成 10 個 slice：

1. **規劃**（`plan_tool_variants.py`）→ `$DATA_ROOT/datasets/audiomcq500k/plan/slice_XX/input.json`
2. **original 的 UQ**：每題只算一次，所有版本共用
3. 每個 slice：**套用工具** → **tool_applied 的 UQ** → **刪除**（`prune_slice.py`：P(True) 低於 original 的音檔刪除，紀錄保留）

```bash
uq/run_500k_pipeline.sh service   # 啟動（systemd 服務 lalm-500k，自動重啟續跑）
uq/run_500k_pipeline.sh status    # 每個 slice 的進度、保留/刪除數、錯誤數、剩餘空間
uq/run_500k_pipeline.sh stop
```

持續查看 log：

```bash
watch -n 600 uq/run_500k_pipeline.sh status
tail -f "$DATA_ROOT/logs/lalm-500k.log" | tr '\r' '\n' | grep --line-buffered -E "^==|/[0-9]+ \[|Error|Traceback"
journalctl --user -u lalm-500k --since today      # 是否被 OOM 終止等
```

輸出：

| 內容 | 位置 |
|---|---|
| 每個 slice 的 manifest、題目清單、保留的音檔 | `$DATA_ROOT/datasets/audiomcq500k/slice_XX/` |
| 每筆的工具、參數、兩邊 P(True)、保留/刪除 | `slice_XX/prune_log.jsonl`、`slice_XX/prune_summary.json` |
| original 的 UQ | `$UQ_RESULT_DIR/audiomcq500k/Qwen2.5-Omni-3B-fp8_pool_original_uq_results_no_tool_chain_results.json` |
| 各 slice tool_applied 的 UQ | `$UQ_RESULT_DIR/audiomcq500k/Qwen2.5-Omni-3B-fp8_slice_XX_tool_applied_uq_results_no_tool_chain_results.json` |

重建已刪除的音檔：從 `prune_log.jsonl` 取出 `action == "deleted"` 的 id 存成 json 清單，
用該 slice 原本的 `build_dataset.py` 指令（見 `uq/run_500k_pipeline.sh`）加上
`--only-ids ids.json --output-dir <新目錄>`。輕量工具可完全重現；SAM-Audio 本身有隨機性，結果不會完全相同。

每個 slice 約 11.3 小時（套用工具約 7 小時，UQ 約 4.3 小時）。

---

## 7. 新 ML 工具的小規模實驗

2026-11-08 跑過一次：從題目池隨機抽 2000 題，每題套用 `tool_config_extra_ml.json`
裡的每個工具，跑 UQ 後依工具分析（original 的 UQ 沿用 500k 的 FP8 結果）。
執行腳本 `run_extra_ml_experiment.sh` 已移除，需要重跑時可從 git 取回：
`git show cdf3fc7:run_extra_ml_experiment.sh > run_extra_ml_experiment.sh`。

結果：`$UQ_RESULT_DIR/<SET>/summary.json`（同時印在 log 最後）。

新增工具的方法：在 `tools/extra_ml_tools.py` 實作一個 `Tool` 子類別 →
在 `tools/_tool_table.py` 與 `tool_use_training/gen_2nd_2_data/tool_appliers.py`
（`APPLIERS`、`_HEAVY_TOOLS_REQUIRING_OUTPUT_PATH`）註冊 → 在設定檔加入工具與其 `env`。

---

## 8. 依 UQ 值篩選、分析與匯出

### 8.1 `uq/uq_threshold_confusion.py`：依門檻篩選並畫 confusion 圖

適用於 original 與 tool_applied **以相同 id 成對**的結果檔（例如 50k 實驗）。

```bash
$PY uq/uq_threshold_confusion.py --threshold 0.8                                    # 預設：P(True) 套用工具後上升，且上升後 >= 0.8
$PY uq/uq_threshold_confusion.py --on delta --metric p_true --threshold 0.1         # ΔP(True) = tool − original >= 0.1
$PY uq/uq_threshold_confusion.py --on delta --metric discrete_semantic_entropy --threshold 1.0
$PY uq/uq_threshold_confusion.py --on delta --metric p_true --threshold 0.1 --below # 改為 <=
```

| 選項 | 說明 |
|---|---|
| `--metric` | `p_true`（預設）、`predictive_entropy`、`length_normalized_entropy`、`discrete_semantic_entropy`、`semantic_entropy` |
| `--on` | `increase`（預設：上升且 tool 值 ≥ 門檻）、`delta`、`abs_delta`、`original`、`tool_applied`、`both`、`either` |
| `--original / --tool-applied` | 指定結果檔（預設為 50k 實驗）；可直接讀執行中的 `.partial.jsonl` |
| `--save-items x.json` | 輸出篩出的題目（工具、兩邊指標、對錯、回答） |
| `--export-dir DIR` | 把篩出的題目匯出成 dataset（兩份 subset、manifest、`filter.json`，預設連音檔一起複製） |

圖檔預設存在 `$UQ_RESULT_DIR/uq_confusion/`。

### 8.2 `uq/analyze_tool_uq.py`：依工具統計（500k、新工具實驗用）

500k 與新工具實驗的 original 結果是共用的（以 `base_id` 配對），用這支分析：

```bash
$PY uq/analyze_tool_uq.py \
    --tool-uq "$UQ_RESULT_DIR/extra_ml_2000/Qwen2.5-Omni-3B-fp8_tool_applied_uq_results_no_tool_chain_results.json" \
    --manifest "$DATA_ROOT/datasets/extra_ml_2000/build/manifest.json" \
    --original-uq "$UQ_RESULT_DIR/audiomcq500k/Qwen2.5-Omni-3B-fp8_pool_original_uq_results_no_tool_chain_results.json" \
    --baseline-slices "$DATA_ROOT/datasets/audiomcq500k" \
    --baseline-uq-glob "$UQ_RESULT_DIR/audiomcq500k/Qwen2.5-Omni-3B-fp8_slice_*_tool_applied_uq_results_no_tool_chain_results.json" \
    --out summary.json
```

每個工具輸出：筆數、正確率變化、T→F / F→T、平均 ΔP(True)、P(True) 上升比例、ΔP > 0.1 / 0.2 的筆數、Δ discrete semantic entropy。

500k 的逐筆 ΔP(True) 也可以直接從 `slice_*/prune_log.jsonl` 讀取（`p_true_original`、`p_true_tool_applied`）。

### 8.3 匯出並上傳到 cluster

```bash
uq/export_and_push.sh                          # ΔP(True) >= 0.1
uq/export_and_push.sh p_true 0.2               # <指標> <門檻>
ON=increase uq/export_and_push.sh p_true 0.8   # 其他篩選規則
```

會先匯出到 `$DATA_ROOT/exports/<指標>_<規則>_ge<門檻>/`，再用 rsync 上傳到
`/work/u1501463/LALM_UQ/exports/`（需輸入 cluster 密碼）。cluster 路徑設定在 `cluster_paths.sh`；
單獨上傳可用 `uq/push_exports_to_nano5.sh <set 名稱>`（`DRY_RUN=1` 只列出不上傳）。

**500k 版本**（original 為共用的 pool 結果，以 manifest 的 `base_id` 配對；10 個 slice 合併成一組）：

```bash
uq/export_and_push_500k.sh                 # ΔP(True) >= 0.2 → exports/audiomcq500k_p_true_delta_ge0.2，再上傳
uq/export_and_push_500k.sh p_true 0.1      # <指標> <門檻>；已匯出過就直接上傳（REEXPORT=1 重新匯出）
$PY uq/export_500k_uq_filtered.py --threshold 0.2   # 只匯出
```

匯出格式與 50k 相同（同一題的多個工具版本各自成為一筆，id 為 `<base_id>__v<k>`），
cluster 上用 `SET=audiomcq500k_p_true_delta_ge0.2 uq/run_qwen3_uq_benchmark.sh` 執行。

### 8.4 整個流程一次執行：`uq/run_full_pipeline.sh`

把「建立 dataset + Qwen2.5 UQ → 依門檻匯出 → 上傳 cluster」串成一支：

| `PIPELINE` | build 步驟 | export 步驟 | 匯出的 set 名稱 |
|---|---|---|---|
| `500k`（預設） | `uq/run_500k_pipeline.sh run`（第 6 節） | `uq/export_500k_uq_filtered.py` | `audiomcq500k_<指標>_<規則>_ge<門檻>` |
| `50k` | `stage3_mcq_rl/run_local_uq.sh`（第 3–5 節） | `uq/uq_threshold_confusion.py --export-dir` | `<指標>_<規則>_ge<門檻>` |

```bash
uq/run_full_pipeline.sh service      # build + export 以 systemd 服務執行（lalm-full-<PIPELINE>，崩潰/OOM 自動重啟續跑）
uq/run_full_pipeline.sh status       # 各步驟是否完成、服務狀態、build 進度
uq/run_full_pipeline.sh push         # 服務完成後，自己執行上傳（需輸入 cluster 密碼；DRY_RUN=1 只列出）
uq/run_full_pipeline.sh run          # 或：在終端機前景跑完 build → export → push
uq/run_full_pipeline.sh stop

PIPELINE=50k THRESHOLD=0.1 uq/run_full_pipeline.sh run       # 換 pipeline / 門檻
METRIC=discrete_semantic_entropy THRESHOLD=1.0 uq/run_full_pipeline.sh service
STEPS="export push" uq/run_full_pipeline.sh run              # 只跑部分步驟（build / export / push）
```

- 每一步都可以中斷後重跑：build 依各自的進度標記跳過已完成部分；export 在 `filter.json` 比所有 UQ 結果檔新時跳過
  （`REEXPORT=1` 強制重新匯出）；rsync 只傳缺少或變更的檔案。
- 上傳需要密碼，所以 `service` 模式不含 push；沒有終端機時 push 會跳過並印出要自己執行的指令。
- 若 `lalm-500k` / `lalm-uq` 服務正在執行，build 步驟會拒絕啟動（避免兩邊同時寫同一份資料）。
- 上傳後在 cluster：`SET=<set 名稱> uq/run_qwen3_uq_benchmark.sh`。

---

## 9. Qwen3-Omni

`uq/qwen3_uq_benchmark.py`：對同一組題目，分別用 original（不用 tool）與 tool 這一側跑 Qwen3-Omni 的 UQ，
輸出與 Qwen2.5 相同格式的結果檔與 summary（正確率提升、confusion、各 UQ 指標的平均變化、各工具統計）。

- **cluster（原始精度）**：照 [`uq/QWEN3_UQ_BENCHMARK.md`](uq/QWEN3_UQ_BENCHMARK.md)，用 `uq/run_qwen3_uq_benchmark.sh`（sbatch 交給 cluster 規範處理）。
- **本機（量化版，llama.cpp IQ2_M）**：`uq/run_qwen3_llamacpp_local.sh`。量化結果與 cluster 的 bf16 結果不可混用。

### 9.1 三種 tool context（`--context`，prompt 定義在 `uq/tool_context.py`）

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

### 9.2 本機執行

預設資料集：最新的 50k（`$DATA_ROOT/datasets/audiomcq_strong_50k_tool_applied_ml40_gated`），
預設輸出：`$DATA_ROOT/exp/qwen3_llamacpp/<資料集名稱>_<QUANT>[_limit<N>]/`。

```bash
CONTEXT=all uq/run_qwen3_llamacpp_local.sh service              # 1→2→3 依序跑（systemd 服務 qwen3-run，崩潰自動重啟續跑）
CONTEXT=before_after uq/run_qwen3_llamacpp_local.sh service     # 只跑其中一種
CONTEXT=all LIMIT=1000 uq/run_qwen3_llamacpp_local.sh service   # 只跑前 1000 題（自動使用獨立的輸出目錄）
uq/run_qwen3_llamacpp_local.sh status                           # 單次查看；不要用 watch / 迴圈輪詢
uq/run_qwen3_llamacpp_local.sh stop
```

- 每種 context 使用各自的 server 設定（`PARALLEL` / `CTX_PER_SLOT`）：`tool_only` 4 / 1536、`before_after` 4 / 2048、
  `agent` 2 / 5120（工具清單約 3k tokens）；可用環境變數覆寫。`agent` 若 OOM，設 `NCMOE`（幾層 MoE 放 CPU）或 `PARALLEL=1`。
- 其他環境變數：`QUANT`（預設 IQ2_M）、`SAMPLES`（預設 0 = 只算 greedy + P(True)）、`SUBSET_DIR`、`OUTPUT_DIR`。
- 重新產生 summary（不需 GPU）：`$PY uq/qwen3_uq_benchmark.py --subset_dir <SUBSET_DIR> --output_dir <OUTPUT_DIR> --model Qwen3-Omni-30B-A3B-Instruct-IQ2_M --context agent --summary_only`

---

## 10. 程式與資料位置一覽

**程式**（repo 根目錄 `/mnt/20F408ADF408876E/tool_LALM_experiment/`）

| 位置 | 內容 |
|---|---|
| `local_env.sh`、`cluster_paths.sh` | 本機 / cluster 路徑設定（本機每次先 `source local_env.sh`） |
| `tools/`、`interface/`、`official_system_prompt.py`、`tool_call_formats.py`、`prompts/` | 共用函式庫：音訊工具、agent 協定、system prompt、tool-call 格式（見 `AGENT_TOOL_DESIGN.md`） |
| `uq/` | **UQ 實驗**（original vs tool-applied），見下表 |
| `tool_use_training/` | 訓練資料生成與訓練：`gen_2nd_2_data/`（建立 tool-applied dataset）、`stage3_mcq_rl/`（AudioMCQ 題庫、RL） |
| `testing_tool_use_benchmark/`、`tool_selection/` | tool-use benchmark、工具有效性分析 |
| `experiments/` | 一次性實驗：`lowp_rounds/`（低 P(True) 重抽工具）、`enhancer_ab/`（語音增強 A/B）、`sep_bench/`（分離後端 benchmark） |
| `legacy/` | 早期 DCASE 時期的腳本與結果檔，已不維護（可能無法直接執行） |
| `audio_edit/`、`generate/`、`gemini/`、`test/` | 早期資料生成與測試 |

**`uq/`**

| 檔案 | 用途 |
|---|---|
| `qwen25_with_tool_chain_evaluation.py`、`uncertainty_quantification_tools/` | UQ 主程式（Qwen2.5-Omni）、UQ 指標計算 |
| `qwen3_uq_benchmark.py`、`tool_context.py` | Qwen3-Omni 成對 UQ、三種 tool context 的 prompt（第 9 節） |
| `run_qwen3_llamacpp_local.sh`、`gpu_phase.sh` | 本機量化 Qwen3-Omni（llama.cpp）、長時間實驗的 GPU 共用規則 |
| `run_UQ_for_stage2_local.sh`、`run_uq_service.sh`、`run_500k_pipeline.sh`、`run_full_pipeline.sh` | 本機 Qwen2.5 成對 UQ、systemd 包裝、500k 分段流程、整個流程 |
| `uq_threshold_confusion.py`、`analyze_tool_uq.py`、`plot_dptrue_sweep_groups.py`、`compare_*.py`、`uq_pair_stats.py`、`uq_subset_stats.py`、`*.jq` | 篩選 / 分析 / 比較 |
| `export_*.py`、`export_and_push*.sh`、`push_exports_to_nano5.sh`、`prepare_dataset_upload.py` | 匯出與上傳到 cluster |
| `run_qwen3_uq_benchmark.sh`、`*.sbatch`、`QWEN3_UQ_BENCHMARK.md`、`PC_TODO_bf16_10k.md` | cluster 端執行（sbatch 從 `uq/` 送出，log 在 `uq/logs/`） |

**資料**（`$DATA_ROOT` 底下）

| 目錄 | 內容 |
|---|---|
| `conda_envs/` | 所有 conda 環境 |
| `models/` | Qwen2.5-Omni-3B、Qwen3-Omni（AWQ / GGUF）、extra_tools 權重 |
| `hf_cache/` | HuggingFace 快取（SAM-Audio、AudioSR 等） |
| `datasets/` | 原始資料、題目池、各實驗的 dataset |
| `exp/eval_result/` | 所有 UQ 結果與分析 |
| `exports/` | 匯出的題目組 |
| `logs/` | 各服務的 log |

---

## 11. 常見問題

| 狀況 | 處理 |
|---|---|
| `data disk not mounted` | `udisksctl mount -b /dev/sda4`，再用對應的 `... service` 指令續跑 |
| vLLM 啟動時 OOM（sampler warm-up） | 調低 `--gpu_memory_utilization`（0.82 以下）或 `--max_num_seqs` |
| 服務被 systemd-oomd 終止 | 看 `journalctl --user -u <服務名>`；服務會自動重啟續跑。長時間任務期間避免開大型程式（瀏覽器分頁過多等） |
| 修改了正在執行的 `.sh` | **不要這樣做**：bash 是邊讀邊執行，修改執行中的腳本會讓它在下一步出錯。要改請先 `stop`，改完再 `service` |
| `.partial.jsonl` 是什麼 | 執行中的進度，完成後才合併成正式的 json；中斷後重跑會自動接續 |
| SAM-Audio 輸出每次不同 | 正常：它從隨機噪聲開始生成 |
| 需要 gated model（SAM-Audio） | `~/anaconda3/bin/huggingface-cli login`，token 存在 `~/.cache/huggingface/token` |
