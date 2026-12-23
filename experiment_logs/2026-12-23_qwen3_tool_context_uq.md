# Qwen3-Omni（IQ2_M）三種 tool context 的 UQ 實驗

| 項目 | 內容 |
|---|---|
| 日期 | 2026-12-10 開始，2026-12-12 14:35 完成；本日誌寫於 2026-12-23 |
| 執行者 | 本機 PC（RTX 4070 12 GB、32 GB RAM），由 Claude Code 依使用者要求執行 |
| 狀態 | 本機量化版完成；cluster bf16 1k 驗證已準備（`uq/qwen3_bf16_contexts.sbatch`），尚未執行 |
| 程式版本 | commit `2a55c0d0d6b00d3a288d0a6cedd0fc2e2209954f`（branch `2_audio`）。正式執行時用的程式與此 commit 相同；只有 `uq/compare_quant_uq.py`、`uq/export_random_subset.py` 的 reference 擴充與 `uq/qwen3_bf16_contexts.sbatch` 是在執行之後才加入的，它們只用於 §10 |
| 結果目錄 | `$DATA_ROOT/exp/qwen3_llamacpp/audiomcq_strong_50k_tool_applied_ml40_gated_IQ2_M/` |

## 1. 目的

先前的 UQ 實驗只把**套用工具後**的音訊給 LALM，結果是正確率下降。本實驗要回答的問題是：同時提供**原始音訊與套用工具後的音訊**時，
模型是否還會變差？如果再把資訊放進本專案 tool-calling agent 的對話格式中，結果又如何？

三種設定（`qwen3_uq_benchmark.py --context`）：

1. `tool_only`：只給套用工具後的音訊（原本的實驗）
2. `before_after`：原始音訊 + 套用後音訊，並用一句文字說明套用了哪個工具與參數
3. `agent`：兩段音訊放進 agent 對話格式（`# Tools` 工具清單 → 題目 → `<tool_call>` → tool 結果 → 要求作答）

三種設定都和同一個 baseline 比較：**只給原始音訊**（original 側）。

## 2. 程式

| 檔案 | 角色 |
|---|---|
| `uq/qwen3_uq_benchmark.py` | 主程式：成對（original / tool 側）跑 greedy 答案 + P(True)（+ 可選 K 次抽樣的 entropy），輸出結果與 summary |
| `uq/tool_context.py` | 三種 context 的 prompt（**唯一定義處**），含各自的 P(True) prompt |
| `uq/uncertainty_quantification_tools/` | UQ 指標；`uncertainty.py::compute_uncertainty_batch` 支援 item 自帶 `verification_prompt`（vLLM 路徑） |
| `uq/run_qwen3_llamacpp_local.sh` | 本機執行：啟動 llama-server、依序跑各 context、崩潰自動重啟續跑、定期進度報告 |
| `uq/uq_progress.py` | 進度與預估完成時間（寫入 `progress.log`） |
| `uq/export_random_subset.py`、`uq/compare_quant_uq.py`、`uq/qwen3_bf16_contexts.sbatch` | cluster bf16 驗證用 |

這次新增或修改的檔案（皆在 commit `2a55c0d`，相對於前一個 commit `f6a1fd7`）：`uq/tool_context.py`（新）、`uq/uq_progress.py`（新）、
`uq/qwen3_bf16_contexts.sbatch`（新）、`uq/qwen3_uq_benchmark.py`、`uq/run_qwen3_llamacpp_local.sh`、
`uq/uncertainty_quantification_tools/uncertainty.py`、`uq/export_random_subset.py`、`uq/compare_quant_uq.py`。
同期間 repo 也做了整理：UQ 程式從根目錄搬到 `uq/`。

> 2026-12-23 之後 repo 再次整理：`stage3_mcq_rl/run_local_uq.sh` 改為 `gen_2nd_2_data/run_local.sh`（不含 UQ 步驟），其他一次性腳本移除。復現請依 §11 checkout `2a55c0d`。

## 3. 資料

**資料集**：`$DATA_ROOT/datasets/audiomcq_strong_50k_tool_applied_ml40_gated`（2026-12-09 產生，50,000 題，每題套用一個工具）。

| 部分 | 題數 | 題目來源 | 工具選擇 |
|---|---|---|---|
| `kept_signal` | 29,918 | AudioMCQ（Clotho + AudioCaps）、audio-contribution = strong 的 50k 題中，非 ML 工具的題目 | 10 種 signal 工具與參數**隨機抽**（`tool_config_local_ml.json`，seed 0），**無任何篩選** |
| `gated_ml` | 20,082 | 同一題庫（94k）中、不與上列重複的 strong 題目 | 4 種 ML 工具由 LLM gate 挑選（見下） |

**建構流程**（指令取自 git 中的 `run_gated_ml_50k.sh` / `run_gated_ml_50k_split.sh`，已從工作樹刪除，可用 `git show f6a1fd7:run_gated_ml_50k.sh` 取回）：

1. 題庫與舊 50k：`tool_use_training/stage3_mcq_rl/run_local_uq.sh`（`TOTAL_N=50000 CONTRIBUTION=strong SEED=0`，
   `TOOL_CONFIG=../gen_2nd_2_data/tool_config_local_ml.json`）→ `audiomcq_strong_50k_tool_applied_ml40`（2026-10-30）
2. ML 部分重新規劃：`tool_use_training/gen_2nd_2_data/plan_gated_ml_tools.py --pool audiomcq_all_94k/uq_subset.json
   --exclude_dataset <舊 50k> --n 20082 --backend llamacpp --model qwen3-omni-IQ2_M --threshold 0.9 --max_attempts 8 --with_answer`
3. ML 部分建置：`build_dataset.py --tool-config tool_config_local_ml.json --min-tools 1 --max-tools 1 --seed 0`，分成 A/B 兩半（`plan/input_a.json`、`input_b.json`）
4. 合併：`merge_gated_dataset.py`，每筆加上 `part` 欄位

**LLM gate**（`tool_use_training/gen_2nd_2_data/llm_tool_gate.py`）：
- 由 Qwen3-Omni IQ2_M **只看文字**（題目、選項、**正確答案**），判斷「聽這個工具的輸出會不會比較容易答對」，P(Yes) ≥ 0.9 才採用。
- 統計：接受率 64%，平均 1.55 次嘗試，有 1 題 fallback，紀錄在 `plan/plan_summary.json`。
- **注意**：gate 和受測模型是同一個模型，而且 gate 看過答案。
- 分離工具（`extract/remove_target`）後端：`tool_config_local_ml.json` 指向 `sep_hybrid`（Mel-Band RoFormer + TIGER-DnR）。
  ML 部分建於 2026-11-21，晚於 11-18 的後端切換，所以應為 sep_hybrid。不過 manifest 沒有記錄後端，這點是推論。

**工具分布**：remove_target 6,703、super_resolution 6,553、extract_target 4,137、clipping 4,054、time_stretch 4,043、
pitch_shift 4,041、denoise 3,891、amplitude_normalize 2,918、trim_silence 2,885、loudness_normalize 2,832、
human_voice_enhance 2,689、spectral_normalize 2,101、pre_emphasis 1,951、remove_dc_offset 1,202（`build_info.json`）。

## 4. 模型與推論設定

| 項目 | 設定 |
|---|---|
| 模型 | Qwen3-Omni-30B-A3B-Instruct，GGUF **IQ2_M**：`$DATA_ROOT/models/Qwen3-Omni-30B-A3B-Instruct-GGUF/requant/q8im-IQ2_M.gguf`（10,169,806,176 bytes，2026-11-18）。由 ggml-org Q8_0 以 imatrix（同目錄 `imatrix-taskcalib.gguf`）量化；確切的量化指令沒有留下紀錄 |
| mmproj | `mmproj-Qwen3-Omni-30B-A3B-Instruct-Q8_0-audio-only.gguf`（710,827,136 bytes；只保留音訊部分） |
| llama.cpp | `llama-server` version 0.8.0-dev，commit `1052f7e`（2026-10-30），`$DATA_ROOT/llama.cpp/build/bin` |
| server 參數 | `-ngl 99 --n-cpu-moe 3 -ub 256 -ctk q8_0 -ctv q8_0 -fa on`；slots / 每 slot context：tool_only 4 × 1536、before_after 4 × 1536、agent 2 × 4608 |
| 取樣 | greedy（temperature 0，`max_tokens` 256）；llama.cpp 的 top-k / top-p / min-p 等全部關閉（`_NEUTRAL_SAMPLING`），與 vLLM 預設一致 |
| UQ | `--uq_num_samples 0`（只算 greedy + P(True)，不算抽樣 entropy）、`--uq_p_true`、`--no-uq_semantic_entropy` |
| Python | 環境 `$DATA_ROOT/conda_envs/lalm_uq`：Python 3.11.18、transformers 4.55.4 |

**指標**：
- `correct` = 正確選項的完整文字出現在 greedy 回答中。
- P(True) = 驗證 prompt 第一個 token 中 True / False 的機率正規化（`p_true_from_first_token_logprobs`）。
- T→F / F→T = 同一題在 original 側與 tool 側的對錯變化。
- 顯著性：McNemar 檢定（有連續性校正），由本日誌另外計算，不在 summary 中。

## 5. Prompt（完整定義見 `uq/tool_context.py`）

`<a>` 是音訊佔位（vLLM：`<|audio_start|><|audio_pad|><|audio_end|>`；llama.cpp 會換成 server 的 media marker），依序對應「原始音檔、處理後音檔」。
三種 context 的題目段與作答要求完全相同：

```
Question: {question}
Choose from the following options:
{choices, one per line}
Please answer with the best choice letter and the full choice text.
```

**original 側與 1. tool_only**（與舊版 `build_standard_prompt` 逐字相同；system 為 Qwen 預設 persona
"You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."）：

```
<|im_start|>system\n{persona}<|im_end|>\n<|im_start|>user\nFocus on the audio clip and answer the question.<a>\n{題目段}<|im_end|>\n<|im_start|>assistant\n
```

**2. before_after**（system 同上；工具說明 = 該工具 `description()` 的第一句；參數取自 manifest，以 JSON 原樣列出）：

```
Original audio: <a>
After applying the tool `remove_target` (Remove a specific sound source from a WAV audio segment.) with parameters {"target_description": "noise"} to the original audio, the audio is: <a>
Focus on the audio clips and answer the question.
{題目段}
```

**3. agent**：
- system 由 `official_system_prompt.compose_system_prompt`（Qwen3-Omni persona 為空）+ `tool_call_formats` 的 `# Tools` 區塊組成，列出資料集用到的 14 個工具的完整 schema，依名稱排序。
- `<tool_call>` 與 tool 結果以 `interface/protocol.py` 渲染。
- tool turn 依 Qwen3 官方 chat template 包在 `<tool_response>` 中。

```
<|im_start|>system\n\n\n# Tools ...(14 個工具)...<|im_end|>
<|im_start|>user
Answer the multiple-choice question about the input audio. You may call one of the audio tools first if processing the audio (e.g. isolating a source, removing noise, zooming into a segment, changing speed/pitch) would help you hear the relevant details; the tool output is shown to you before your next turn. Then answer with the best choice letter and the full choice text.

Input audio: <audio_0><a>

{題目段}<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "time_stretch", "arguments": {"rate": 0.9, "audio_id": "audio_0"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
Output of step 1: <audio_1><a>
</tool_response><|im_end|>
<|im_start|>user
Now answer the question with the best choice letter and the full choice text.
<|im_end|>
<|im_start|>assistant
```

最後那個 user turn（"Now answer ..."）是 pilot 之後才加的，原因見 §7。

**P(True)**：
- original 與 1：沿用舊版 `build_self_verification_prompt`（單一音訊，`Proposed answer: ... Considering the audio, is the proposed answer correct? Respond with exactly one word: True or False.`）。
- 2：同一段兩行 context 之後，接 `Question / Choices / Proposed answer / Considering the audio ...`。
- 3：對話照用到 `<tool_response>` 為止（不含 "Now answer" 那一輪），再接一個 user turn：`Proposed answer: ...\nConsidering the audio, ...`。

結果檔中，agent prompt 的 system turn 以佔位字串取代（`stored_prompt`，否則 50k 筆約 600 MB）。

## 6. 執行

```bash
cd /mnt/20F408ADF408876E/tool_LALM_experiment
udisksctl mount -b /dev/sda4          # 資料碟（若未掛載）
CONTEXT=all uq/run_qwen3_llamacpp_local.sh service   # 依序 tool_only → before_after → agent
CONTEXT=all uq/run_qwen3_llamacpp_local.sh status    # 進度與預估完成時間
```

| context | 開始 | 結束 | 歷時 | 速度 |
|---|---|---|---|---|
| tool_only（original + tool 側，100k 單位） | 12-10 17:29 | 12-11 13:42 | 約 20.2 h（12-11 00:13 暫停約 1 分鐘以修改 agent） | 0.72 s/單位 |
| before_after（50k） | 12-11 13:42 | 12-12 00:55 | 11.2 h | 0.81 s/題 |
| agent（50k） | 12-12 00:55 | 12-12 14:35 | 13.7 h | 0.98 s/題 |

整個正式執行過程沒有失敗或重啟（`run.log` 中沒有 `run failed`）。

## 7. 過程中的問題與處理

1. **GPU 記憶體不足**：模型 + mmproj 約 10.9 GB，桌面另佔 0.3–0.45 GB。`--n-cpu-moe 0` 時：
   - 兩段音訊的請求，音訊編碼器 554 MiB 的 buffer 配置失敗，llama-server segfault；
   - 桌面佔用升到約 0.45 GB 後，連單一音訊（tool_only）也失敗。

   處理：三種 context **一律 `--n-cpu-moe 3`**（3 層 MoE 放 CPU），三者使用相同設定。失敗的第一次嘗試保留在 `run.failed_ncmoe0.log`。
2. **agent context 不作答**：最初版本（沒有最後的 "Now answer" turn）在 16 題 pilot 中，**16/16** 的回答都是再呼叫一個工具
   （例如對 `audio_1` 做 `human_voice_enhance`），沒有作答。
   - 處理：在 tool 結果之後加一個 user turn 要求作答。加入後 pilot 中 15/16 作答、13/16 答對。
   - 正式執行中仍有 **6,062 題（12.1%）**回答 `<tool_call>`，依規則算答錯，計數在 `..._agent_summary.json` 的 `tool_side_extra_tool_calls`。
3. **進度報告**：`run_qwen3_llamacpp_local.sh` 每 30 分鐘及每個 context 開始、結束時，把進度、速度與預估完成時間寫入 `progress.log`。

## 8. 結果

Baseline（只給原始音訊）：正確率 **86.92%**，平均 P(True) **0.914**。

### 8.1 整體（50,000 題）

| 實驗 | 正確率 | 提升 | T→F | F→T | 淨增 | McNemar p | 平均 P(True) |
|---|---|---|---|---|---|---|---|
| 1. tool_only | 82.59% | −4.33% | 3,285 | 1,120 | −2,165 | 3.5e-233 | 0.891 |
| 2. before_after | 87.28% | **+0.37%** | 1,210 | 1,393 | +183 | 3.6e-04 | 0.865 |
| 3. agent | 75.77% | −11.15% | 6,742 | 1,169 | −5,573 | ≈0 | 0.733 |

實驗 3 只看有作答的 43,938 題時，正確率 86.22%；同一批題目的 baseline 為 87.79%，仍低 1.6%。

### 8.2 依資料集部分（隨機工具 vs gate 篩選的 ML 工具）

| 實驗 | 部分 | n | 原始 | 處理後 | 提升 | T→F | F→T | 淨增 | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| 1 | kept_signal | 29,918 | 86.89% | 83.56% | −3.33% | 1,633 | 636 | −997 | 4.4e-97 |
| 1 | gated_ml | 20,082 | 86.95% | 81.13% | −5.82% | 1,652 | 484 | −1,168 | 1.1e-140 |
| 2 | kept_signal | 29,918 | 86.89% | 87.08% | +0.18% | 787 | 842 | +55 | **0.18（不顯著）** |
| 2 | gated_ml | 20,082 | 86.95% | 87.59% | +0.64% | 423 | 551 | +128 | 4.7e-05 |
| 3 | kept_signal | 29,918 | 86.89% | 75.97% | −10.93% | 3,961 | 692 | −3,269 | ≈0 |
| 3 | gated_ml | 20,082 | 86.95% | 75.48% | −11.47% | 2,781 | 477 | −2,304 | ≈0 |

### 8.3 依工具（正確率）

| 工具 | 類別 | n | 原始 | 1 | 2 | 3 | 3 未作答 |
|---|---|---|---|---|---|---|---|
| remove_target | gated_ml | 6,703 | 0.866 | 0.808 | 0.871 | 0.703 | 1,250 |
| super_resolution | gated_ml | 6,553 | 0.868 | 0.868 | 0.879 | 0.790 | 534 |
| extract_target | gated_ml | 4,137 | 0.860 | 0.772 | 0.864 | 0.721 | 629 |
| clipping | kept_signal | 4,054 | 0.875 | 0.838 | 0.875 | 0.592 | 1,307 |
| time_stretch | kept_signal | 4,043 | 0.865 | 0.797 | 0.868 | 0.771 | 396 |
| pitch_shift | kept_signal | 4,041 | 0.869 | 0.760 | 0.861 | 0.821 | 89 |
| denoise | kept_signal | 3,891 | 0.856 | 0.847 | 0.861 | 0.756 | 456 |
| amplitude_normalize | kept_signal | 2,918 | 0.875 | 0.879 | 0.883 | 0.856 | 56 |
| trim_silence | kept_signal | 2,885 | 0.874 | 0.869 | 0.877 | 0.734 | 476 |
| loudness_normalize | kept_signal | 2,832 | 0.868 | 0.868 | 0.871 | 0.844 | 38 |
| human_voice_enhance | gated_ml | 2,689 | 0.896 | 0.742 | 0.900 | 0.851 | 107 |
| spectral_normalize | kept_signal | 2,101 | 0.875 | 0.857 | 0.881 | 0.838 | 68 |
| pre_emphasis | kept_signal | 1,951 | 0.875 | 0.844 | 0.872 | 0.763 | 243 |
| remove_dc_offset | kept_signal | 1,202 | 0.863 | 0.867 | 0.869 | 0.579 | 413 |

### 8.4 與 Qwen2.5-Omni-3B 的對照（只有實驗 1 的設定）

同一批 29,918 題 `kept_signal`（音檔相同）。Qwen2.5 的結果來自舊版 50k 的 UQ：
`$DATA_ROOT/exp/eval_result/Qwen2.5-Omni-3B_audiomcq_strong_50k_ml40_*`，bf16，vLLM。

| 模型 | 原始 → 處理後 | 提升 | T→F | F→T | 平均 ΔP(True) |
|---|---|---|---|---|---|
| Qwen2.5-Omni-3B（bf16） | 84.00% → 79.35% | −4.65% | 1,986 | 596 | −0.019 |
| Qwen3-Omni IQ2_M | 86.89% → 83.56% | −3.33% | 1,633 | 636 | −0.019 |

### 8.5 錯→對案例檢查（實驗 2，2026-12-24 補充）

問題：實驗 2 的 1,393 題錯→對，是不是因為工具處理後的音訊真的幫助作答？

**方法**：
- 對 baseline 答錯的題目，按工具計算實驗 2 的錯→對比例。
- 用波形比較量測工具實際改了多少：增益匹配後計算相關係數與殘差 SNR。
- 每種工具隨機抽 3 題（seed 1）逐題檢查。只看了題目與訊號指標，**沒有人工聆聽**。

**各工具的錯→對比例**：

| 工具 | 錯→對比例 | 錯→對 / baseline 答錯 | 對→錯比例 |
|---|---|---|---|
| time_stretch | 25.1% | 137/546 | 3.6% |
| amplitude_normalize | 23.8% | 87/365 | 2.5% |
| pitch_shift | 23.2% | 123/531 | 4.4% |
| super_resolution | 22.2% | 192/866 | 2.1% |
| denoise | 21.2% | 119/562 | 2.9% |
| spectral_normalize | 20.9% | 55/263 | 2.3% |
| extract_target | 20.7% | 120/580 | 2.9% |
| remove_target | 20.6% | 185/896 | 2.7% |
| loudness_normalize | 20.3% | 76/374 | 2.7% |
| remove_dc_offset | 19.4% | 32/165 | 2.4% |
| human_voice_enhance | 19.4% | 54/279 | 1.9% |
| trim_silence | 19.2% | 70/364 | 2.4% |
| clipping | 19.1% | 97/507 | 2.8% |
| pre_emphasis | 18.9% | 46/244 | 3.0% |

`amplitude_normalize` 與 `loudness_normalize` 的輸出只是原始波形乘上一個增益：抽查的 3 題相關係數都是 1.0000，內容完全沒變。
這兩種工具的錯→對比例（23.8%、20.3%）和 ML 工具相同。

另外，1,393 題錯→對中只有 584 題（42%）在實驗 1（只給處理後音訊）也答對。

**逐題檢查**：

| id | 工具 | 波形變化 | 題目 → 正解（baseline 答案） | 判斷 |
|---|---|---|---|---|
| audiocaps_94751_9344 | extract_target noise | corr 1.000，輸出與原檔相同 | 出現兩次的機械聲 → motor roaring then restarting（engine revving then stalling） | 工具沒有作用，答對與工具內容無關 |
| audiocaps_98952_24688 / 87348_21808 / 100239_6569 | amplitude / loudness normalize | corr 1.0000，只差增益 | 事件順序、聲音組合 | 只是同一段音訊聽兩次 |
| audiocaps_40295_64375 | remove_target noise | −39.5 dB，幾乎只剩靜音 | 背景機械聲 → engine running steadily | 工具把要辨識的聲音整個刪掉了，使用不合理；實驗 1 只聽這段近乎靜音的音訊也答對，屬於猜中 |
| audiocaps_56407_86255 | human_voice_enhance | −40 dB，corr 0.26 | 伴隨音樂的聲音 → clicking and hissing | 題目問非人聲的聲音，增強人聲（並抹除其他聲音）方向相反 |
| audiocaps_41744_26258 | remove_target noise | −1.4 dB，corr 0.90 | 男人說完後發生什麼 → people clapping | 掌聲可能被當成 noise 移除，對作答沒有明顯幫助 |
| audiocaps_59722_7284 | pitch_shift −5 | 音高下降 | 說話與哭聲是誰 → adult males and children（adult females） | 降音高讓聲音聽起來更像男性，剛好朝正解方向；這是工具扭曲了被問的屬性，碰巧對到，不是真的有幫助 |
| audiocaps_96737_60596 | extract_target vocals | −3.7 dB，corr 0.82 | 人聲最明顯的特徵 → mimic flowing water | 工具與題目相關，**合理**；但實驗 1、3 都答錯 |
| audiocaps_48522_15955 | remove_target noise | −2.7 dB，corr 0.84 | 這個人在做什麼 → snoring softly（breathing heavily） | 去除背景雜訊後主聲音較清楚，**勉強合理** |

**結論**：
- 實驗 2 的錯→對比例在所有工具上都約 19–25%，包括內容完全沒變的增益類工具。因此這些錯→對主要來自「再聽一次音訊、prompt 不同」造成的答案翻轉，**不是工具內容的貢獻**。
- 抽查的個案中，找不到能明確歸因於工具內容的錯→對；不少個案的工具使用本身就不合理（刪除目標聲音、增強錯誤的聲源、改變被問的屬性）。
- §8.1 的淨增 +0.37% 應該解讀為「多聽一次」與 prompt 差異的效果。gated_ml 部分略高（+0.64%），可能與 gate 看過答案有關。
- 要分離這兩種效應，可加一組**對照**：before_after 格式，但第二段音訊就是原始音訊（或 amplitude_normalize）。工具真正的效果 = 實驗 2 − 對照組。

### 8.6 依 P(True) 提升篩選（實驗 2，2026-12-24 補充）

**篩選條件**：ΔP(True) = 實驗 2 的 P(True) − 原始側的 P(True) ≥ 門檻。
**對照組**：`amplitude_normalize` 與 `loudness_normalize`，輸出只差增益，內容不變。
**檢定**：錯→對 vs 對→錯用二項檢定；工具組 vs 增益類的比較用 Fisher 檢定。

| 群組 | ΔP(True) ≥ | n | 原始正確率 | 實驗2正確率 | 變化 | 錯→對 | 對→錯 | p |
|---|---|---|---|---|---|---|---|---|
| 全部 | 0.2 | 1,096 | 51.5% | 67.7% | +16.2% | 295 | 117 | 7.8e-19 |
| 全部 | 0.5 | 192 | 38.5% | 71.9% | +33.3% | 91 | 27 | 2.7e-09 |
| 全部 | 0.8 | 21 | 42.9% | 81.0% | +38.1% | 10 | 2 | 3.9e-02 |
| kept_signal | 0.2 | 603 | 51.9% | 67.2% | +15.3% | 155 | 63 | 3.9e-10 |
| kept_signal | 0.5 | 110 | 42.7% | 68.2% | +25.5% | 46 | 18 | 6.2e-04 |
| kept_signal | 0.8 | 14 | 42.9% | 78.6% | +35.7% | 7 | 2 | 0.18 |
| gated_ml | 0.2 | 493 | 50.9% | 68.4% | +17.4% | 140 | 54 | 5.5e-10 |
| gated_ml | 0.5 | 82 | 32.9% | 76.8% | +43.9% | 45 | 9 | 7.3e-07 |
| gated_ml | 0.8 | 7 | 42.9% | 85.7% | +42.9% | 3 | 0 | 0.25 |
| 增益類（內容不變） | 0.2 | 135 | 54.1% | 65.2% | +11.1% | 32 | 17 | 0.044 |
| 增益類（內容不變） | 0.5 | 22 | 54.5% | 77.3% | +22.7% | 8 | 3 | 0.23 |
| 增益類（內容不變） | 0.8 | 4 | 50.0% | 75.0% | +25.0% | 2 | 1 | 1.0 |
| 其他工具 | 0.2 | 961 | 51.1% | 68.1% | +17.0% | 263 | 100 | 5.0e-18 |
| 其他工具 | 0.5 | 170 | 36.5% | 71.2% | +34.7% | 83 | 24 | 8.6e-09 |
| 其他工具 | 0.8 | 17 | 41.2% | 82.4% | +41.2% | 8 | 1 | 0.039 |

**其他工具 vs 增益類**（錯→對 / 對→錯 的 Fisher 檢定）：
- 門檻 0.2：OR 1.40，p = 0.31
- 門檻 0.5：OR 1.30，p = 0.71

**當作選擇規則時的整體正確率**：ΔP(True) ≥ 門檻時採用實驗 2 的答案，否則採用原始答案。

| 門檻 | 整體正確率 |
|---|---|
| 0.2 | 87.28% |
| 0.5 | 87.05% |
| 0.8 | 86.94% |

baseline 為 86.92%；全部採用實驗 2 的答案也是 87.28%。

**結論**：
- 被篩出的題目正確率確實大幅上升，但這主要是**選擇效應**：
  - 被篩出的題目原始正確率只有 39–54%，本來就是模型沒把握、容易翻轉的題目。
  - 篩選條件用到了新答案的 P(True)，而 P(True) 和答案正確與否相關。
- 內容完全不變的增益類工具，在相同門檻下也有 +11% 到 +23% 的提升。改變內容的工具多出約 6–12 個百分點，但差異不顯著（p 為 0.31 與 0.71）。
- 用 P(True) 選擇答案，整體正確率不會比「全部用實驗 2」更好。

### 8.7 ΔP(True) ≥ 0.5 的錯→對案例：工具是否比較合理（2026-12-24 補充）

**問題**：§8.6 用 P(True) 提升篩出的題目，工具使用是否比 §8.5 隨機抽的案例更合理？

**方法**：
- 從 ΔP(True) ≥ 0.5 的 91 題錯→對中，以 seed 2 每種工具抽 2 題，共 26 題，逐題檢查。
- 用與 §8.5 相同的訊號指標判斷工具改變了多少；同樣沒有人工聆聽。

**整體分布**：
- 工具分布：篩選組與全體幾乎相同（例如 remove_target 14.6% vs 13.4%、super_resolution 13.0% vs 13.1%）。只有 human_voice_enhance 偏多（8.3% vs 5.4%），spectral_normalize 偏少（1.0% vs 4.2%）。
- 內容幾乎不變的比例。判定方式：原始與處理後長度差 ≤ 50 個樣本，截成同長後相關係數 > 0.99。

| 群組 | 內容幾乎不變的比例 |
|---|---|
| ΔP ≥ 0.5 全部 | 21.4%（41/192） |
| ΔP ≥ 0.5 錯→對 | 16.5%（15/91） |
| 隨機 1,000 題 | 28.3% |

  篩選組略少於隨機題目（二項檢定約 p ≈ 0.03 與 p ≈ 0.01），但仍有約 1/6 的錯→對發生在工具完全沒作用的題目上。
  （初版以長度差 ≤ 10 個樣本判定，得到 7.3% / 5.5% / 8.8%，結果偏低：多數工具會讓輸出少約 23 個樣本，2026-12-24 已更正。）

**逐題判斷（26 題）**：

| 判斷 | 題數 | 例子 |
|---|---|---|
| 工具沒有改變內容 | 8 | amplitude / loudness normalize ×4、remove_dc_offset ×2、trim_silence ×1（沒剪掉東西，corr 1.00）、remove_target background sound ×1（corr 0.97、−0.3 dB）。P(True) 照樣大幅上升，例如 0.14 → 0.93、0.01 → 0.88 |
| 工具與題目無關或不合理 | 8 | extract_target background music 用在「鐘聲」題（輸出 −53.7 dB，近乎靜音）；super_resolution(speech) 用在機械聲題；time_stretch ×2、pitch_shift +3、clipping ×2 與題目無對應；denoise 可能把要辨識的爵士樂背景當成噪音去掉 |
| 工具扭曲被問的屬性，碰巧推向正解 | 3 | pitch_shift −4：正解是「low humming」（原答 high ringing）；pre_emphasis 提升高頻：正解是「兩男一女」（原答全是男聲）；denoise spectral subtraction 用在火車聲題 |
| 合理，可能有幫助 | 7 | remove_target background sound：正解「person speaking」伴隨嗶聲；human_voice_enhance ×2：「man humming alongside speech」「man shouting then distant blast」；super_resolution(speech)：「two people speaking」；pre_emphasis：提高 ticking、壓低 buzzing（正解 ticking clock）；extract_target vocals：鳥鳴題，語意上勉強相符 |

這 7 題「合理」中，有 3 題在實驗 1（只聽處理後的音訊）答錯。

**結論**：
- 用 ΔP(True) 篩選，挑出的工具並沒有明顯比較合理；篩選組中「工具沒作用」的題目只略少於隨機題目。
- 約三分之一的題目，工具完全沒有改變音訊，P(True) 卻一樣大幅上升。所以 P(True) 的上升反映的是「答案變了而且模型對新答案較有信心」，和工具內容無關。
- 合理的工具使用集中在語音相關的題目（human_voice_enhance、移除背景聲以保留語音）。這是唯一值得在對照實驗中特別看的方向。

### 8.8 訊號處理工具（kept_signal，2026-12-24 補充）

這部分的工具與參數都是隨機抽取，與題目無關。分析時以 `amplitude_normalize` + `loudness_normalize`（內容不變）為對照組。

**各工具的效果**：

| 工具 | n | 內容不變比例（抽 60） | 實驗1 Δ | 實驗2 Δ | 實驗2 錯→對 / 對→錯 | McNemar p | vs 對照組 OR, Fisher p |
|---|---|---|---|---|---|---|---|
| clipping | 4,054 | 0% | −3.7% | −0.0% | 97/98 | 1.00 | 0.80, 0.23 |
| time_stretch | 4,043 | 0% | −6.8% | +0.3% | 137/125 | 0.50 | 0.88, 0.50 |
| pitch_shift | 4,041 | 0% | −10.9% | −0.8% | 123/155 | 0.06 | **0.64, 0.01** |
| denoise | 3,891 | 0% | −0.9% | +0.5% | 119/98 | 0.17 | 0.98, 0.93 |
| amplitude_normalize | 2,918 | 100% | +0.4% | +0.8% | 87/64 | 0.07 | — |
| trim_silence | 2,885 | 77% | −0.5% | +0.3% | 70/61 | 0.48 | 0.92, 0.75 |
| loudness_normalize | 2,832 | 100% | −0.0% | +0.3% | 76/67 | 0.50 | — |
| spectral_normalize | 2,101 | 3% | −1.8% | +0.6% | 55/43 | 0.27 | 1.03, 1.00 |
| pre_emphasis | 1,951 | 0% | −3.1% | −0.3% | 46/51 | 0.68 | 0.72, 0.20 |
| remove_dc_offset | 1,202 | 100% | +0.4% | +0.6% | 32/25 | 0.43 | 1.03, 1.00 |

- 「內容不變比例」：每種工具抽 60 題，截成同長後相關係數 > 0.99 的比例。
- `amplitude_normalize` 有 7% 的題目出現削波，`remove_dc_offset` 為 8%。
- `trim_silence` 有 77% 沒有剪掉任何東西。
- `denoise` 與原始的相關係數接近 0，可能是相位或時間偏移造成，不能據此判斷內容被破壞。

**clipping**：一律保留開頭、剪掉後段。分組時以 10 秒片段估算保留長度：

| 題型（關鍵字：after / then / end / sequence 等） | 剪後長度 | n | 原始 | 實驗1 | 實驗2 |
|---|---|---|---|---|---|
| 時序／結尾題 | < 6 s | 386 | 89.1% | 75.6% | 90.2% |
| 時序／結尾題 | ≥ 6 s | 558 | 88.9% | 83.5% | 87.6% |
| 其他題 | < 6 s | 1,232 | 88.2% | 84.0% | 87.6% |
| 其他題 | ≥ 6 s | 1,878 | 86.3% | 85.4% | 86.8% |

**pitch_shift 對性別答案的影響**：只看選項同時含男性與女性／小孩的題目。

| 移調 | n | 答男聲的比例：原始 / 實驗1 / 實驗2 | 正確率：原始 / 實驗1 / 實驗2 |
|---|---|---|---|
| 降 | 273 | 60.1% / **73.6%** / 61.9% | 95.6% / 74.0% / 90.5% |
| 升 | 237 | 63.7% / **44.7%** / 61.6% | 97.5% / 71.3% / 93.7% |

**結論**：
- 訊號處理工具在實驗 2 都沒有顯著的正效果，沒有任何一個工具優於對照組。
- `pitch_shift` 是唯一顯著比對照組差的工具（p = 0.01）：
  - 移調會系統性地改變性別判斷（降調 → 答男聲多 13.5 個百分點，升調 → 少 19 個百分點）。
  - 實驗 2 有原始音訊可參照，偏差大致被修正，但這類題目的正確率仍比原始低 4–5 個百分點。
- `clipping` 剪掉後段：時序題在只聽剪後音訊時（實驗 1）掉 13.5 個百分點；實驗 2 因為有原始音訊而恢復。
- `time_stretch`、`pre_emphasis`、`spectral_normalize`、`denoise` 在實驗 2 都與對照組無差異。
- 隨機抽取的訊號工具對作答沒有幫助：它們若不是破壞資訊（剪掉、移調），就是沒有影響。實驗 2 只是靠原始音訊抵消了破壞。

## 9. 結論與限制

- **只給處理後的音訊會變差**（−4.33%），兩個模型方向一致。ML 工具（gate 篩選）掉得更多（−5.82%），其中 `human_voice_enhance` −15.4%、`pitch_shift` −10.9% 最嚴重。
- **同時給原始與處理後的音訊，就不再變差**，但在隨機工具上**沒有顯著提升**（+0.18%，p = 0.18）。整體 +0.37% 主要來自 gate 篩選的部分（+0.64%）。
  gate 用的是同一個模型而且看過答案，屬於帶答案資訊的工具選擇，這部分提升可能高估實際使用時的效果。
  §8.5 的逐題檢查顯示：錯→對比例在內容完全不變的增益類工具上也一樣高，所以這個提升主要來自多聽一次音訊與 prompt 的差異，不是工具內容。
- **agent 格式最差**：12.1% 的題目不作答；即使只看有作答的題目，仍比 baseline 低 1.6%。P(True) 也下降最多（0.914 → 0.733）。
- **P(True) 在三種設定都下降**，包括正確率略升的實驗 2。
- **限制**：
  - 只有一個模型，而且是 2-bit 量化版。先前的 cluster bf16 比較顯示，量化版看到的小幅「工具有幫助」在 bf16 上多半不成立，所以實驗 2 的小幅差異需要 bf16 驗證（§10）。
  - 只用 greedy + P(True)，沒有算抽樣 entropy（`SAMPLES=0`）。
  - llama.cpp 的平行批次可能造成極少量不確定性（未量測）。

## 10. 後續：cluster bf16 1k 驗證（已準備，尚未執行）

- 匯出：`$DATA_ROOT/exports/audiomcq50k_gated_random1k_s0`
  - 本資料集隨機 1,000 題（seed 0，未篩選；kept_signal 607、gated_ml 393）
  - `reference/` 內含本實驗三種 context 在這 1,000 題上的 IQ2_M 結果
  - 產生指令：`uq/export_random_subset.py --subset-dir <資料集> --n 1000 --seed 0 --export-dir ... --ref-dir <本實驗結果目錄>`
- 上傳：`uq/push_exports_to_nano5.sh audiomcq50k_gated_random1k_s0`（需要 cluster 密碼）
- cluster（在 `uq/` 下送出）：
  - `SMOKE=1 sbatch --time=00:30:00 qwen3_bf16_contexts.sbatch`：每個 context 16 題
  - `sbatch qwen3_bf16_contexts.sbatch`：全部 1k；結束時對每個 context 跑 `compare_quant_uq.py`（bf16 vs IQ2_M）
  - vLLM 路徑的多音訊 prompt（實驗 2、3）在本機無法測試，必須先跑 smoke。

## 11. 復現步驟

1. `git checkout 2a55c0d`，`source local_env.sh`；`DATA_ROOT` 需含 §3、§4 的資料集、GGUF 與 llama.cpp build。
2. 若要從頭重建資料集：依 §3 的指令。LLM gate 與分離工具都有隨機性，重建出的 ML 部分不會完全相同；要完全復現請直接使用原資料集目錄。
3. `CONTEXT=all uq/run_qwen3_llamacpp_local.sh service`，預設使用與本實驗相同的資料集、模型與 server 參數；輸出到新的 `OUTPUT_DIR` 可避免覆蓋。
4. 重算 summary（不需 GPU）：

   ```bash
   $PY uq/qwen3_uq_benchmark.py --subset_dir <資料集> --output_dir <結果> \
       --model Qwen3-Omni-30B-A3B-Instruct-IQ2_M --context <ctx> --summary_only
   ```

5. §8.2、§8.3 的分部分與分工具表格、McNemar 檢定，由結果檔與 `manifest.json` 的 `part` / `tool_chain` 計算，
   做法與 summary 的 `per_tool` 相同。

## 12. 結果檔

`$DATA_ROOT/exp/qwen3_llamacpp/audiomcq_strong_50k_tool_applied_ml40_gated_IQ2_M/`：

| 檔案 | 內容 |
|---|---|
| `Qwen3-Omni-30B-A3B-Instruct-IQ2_M_original_uq_results_no_tool_chain_results.json` | original 側（三種 context 共用） |
| `..._tool_applied_uq_results_...json` / `..._summary.json` | 實驗 1 |
| `..._tool_applied_before_after_uq_results_...json` / `..._before_after_summary.json` | 實驗 2 |
| `..._tool_applied_agent_uq_results_...json` / `..._agent_summary.json` | 實驗 3 |
| `run.log`、`progress.log`、`progress_state.jsonl`、`speed_prior.json`、`run.failed_ncmoe0.log` | 執行紀錄 |

Pilot（40 題）在 `..._IQ2_M_limit40/`，不屬於正式結果。
