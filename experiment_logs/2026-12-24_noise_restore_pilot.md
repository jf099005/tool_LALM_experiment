# 干擾與還原工具先導實驗（MMAU + MMAR，200 題）

| 項目 | 內容 |
|---|---|
| 日期 | 2026-12-24，02:20 開始，03:56 完成；噪音 follow-up（§8.7）07:47–08:10 |
| 執行環境 | 本機 PC（RTX 4070 12 GB），由 Claude Code 依使用者要求執行 |
| 狀態 | 完成（小規模先導；使用者要求先以少量資料為主，checkpoint 為 12/24 11:00） |
| 程式版本 | branch `noise-dataset`，基於 commit `4ad8f46`，**另有未提交的變更**：`noise_restore/`（新）、`tools/restore_tools.py`（新）、`tools/denoise.py`、`tools/_tool_table.py`、文件 |
| 結果目錄 | `$DATA_ROOT/exp/noise_restore/pilot200/` |

## 1. 目的

依 `noise_dataset_construct.md`，對 MMAU / MMAR 音訊加入干擾，回答：

1. 目前的 toolset 能不能把干擾後的音訊**還原**？
2. **能還原干擾的工具，是不是好的工具選擇**（下游 LALM 答對率是否提升）？

與方向文件的差異：文件建議先導實驗用非 MMAU/MMAR 資料，本次依使用者指示直接用 MMAU/MMAR。因此這批資料**只能評測，不可訓練**，
也不應再拿同一批題目選工具後回報最終成績。

## 2. 程式

| 檔案 | 角色 |
|---|---|
| `noise_restore/build.py` | 選題、加干擾、套還原工具（`VARIANTS` 是干擾與工具的唯一定義） |
| `noise_restore/metrics.py` | 還原指標 |
| `noise_restore/qa.py` | Qwen3-Omni 作答 |
| `noise_restore/analyze.py` | 產生 `summary.md`（本日誌 §8 的表） |
| `noise_restore/followup.py`、`followup.sh` | 噪音 follow-up（§8.7）：混回原音、AudioSep、−10 dB |
| `noise_restore/run_local.sh` | systemd 服務，依序執行全部步驟，可續跑 |

工具修改：

- **`tools/denoise.py` 修正 bug**：原本 `stft(boundary=None)` 搭配預設的 `istft`，四種演算法的輸出都**提前 1024 個取樣點**（16 kHz 下 64 ms），
  開頭被切掉、結尾補零。脈衝測試：輸入在 40000，舊版輸出在 38976，修正後在 40000；`noise_factor=0` 時修正後與輸入誤差 1.2e-7。
  **先前用 `denoise` 產生的資料（stage-1、50k UQ 的 3,891 題）都是舊版行為。**
- `denoise` 的 `adaptive` 向量化：5 秒音訊 3.6 s → 0.09 s，噪音估計與原迴圈相同（已比對）。
- 新增 `time_stretch_hq`（Rubber Band）與 `change_speed`（重取樣，速度與音高一起變）。只放進 `_tool_table.py`，
  **沒有加入 `tools_registry`**，所以模型看到的 toolset 與 system prompt 不變。

## 3. 資料

- 來源：MMAU test-mini、MMAR 各 1,000 題；seed 0；各取 100 題，依題型（speech / sound / music / mix）輪流抽取。
- 排除（`select_stats.json`）：答案可能被干擾改變的題目，以關鍵字比對題目與選項（tempo、BPM、音高、和弦、時長、時間點、音量、節奏等；MMAU 343、MMAR 185 題）；
  長度不在 2–30.5 s（11、5 題）；選項重複或答案不在選項中（27、5 題）。剩餘題庫 619、805 題。
  **偏差**：結論不適用於被排除的題型。
- 全部轉成 16 kHz mono（LALM 音訊編碼器的輸入格式）。

| 干擾 | 作法 |
|---|---|
| `noise` | 加入 ESC-50 環境音（rain、sea_waves、wind、vacuum_cleaner、engine、washing_machine、train、airplane，隨機一段循環），SNR 0 dB |
| `pad` | 前、後各補 2–8 s 數位靜音 |
| `stretch_x2` / `stretch_x0.5` | 現有 `time_stretch`（librosa），長度減半 / 加倍，音高不變 |
| `speed_x2` | 重取樣，長度減半、音高升八度；4 kHz 以上內容因此永久遺失 |
| `silence` | 等長全靜音（對照） |

還原工具的參數（變速倍率、`clipping` 的時間點）用的是**已知的正確值**，所以是上限；`trim_silence` 與降噪不需要已知資訊。

## 4. 模型與推論設定

- Qwen3-Omni-30B-A3B-Instruct GGUF **IQ2_M** + audio-only mmproj Q8_0，llama-server 4 slots × 1536、`--n-cpu-moe 3`，
  其餘同 [2026-12-23 日誌](2026-12-23_qwen3_tool_context_uq.md) §4（`uq/run_qwen3_llamacpp_local.sh server`）。
- Greedy，`n_predict` 48，中性取樣設定。
- `correct`：正確選項的完整文字出現在回答中（同 `uq/`）。p(correct)：第一個 token 上正確選項字母的機率，對所有選項字母正規化。
- 檢定：同題配對；McNemar exact；95% CI 為對題目 bootstrap 4,000 次。**p 值未做多重比較校正**（工具效果共 17 個比較）。
- 還原指標：128-band log-mel 平均絕對差（各自以最大值為 0 dB，floor −80 dB；扣除 ≤0.5 s 的固定位移）；SI-SDR（變速後相位不保留，不具意義）。

## 5. Prompt

同 `uq/tool_context.py` 的 `tool_only`：單一音訊 + 題目 + 選項，**不告訴模型有干擾或用過工具**。

## 6. 執行

```bash
cd noise_restore && ./run_local.sh service 100    # 每個 benchmark 100 題；中斷後重跑同一指令即可續跑
./run_local.sh status
```

| 步驟 | 時間 |
|---|---|
| 選題、加干擾 | 02:22–02:30 |
| 還原（4,000 檔，0 錯誤） | 02:30–03:08 |
| 指標 | 03:08–03:12（03:15 加入位移對齊後重算） |
| QA（24 條件 × 200 = 4,800 筆，未重啟） | 03:12–03:56 |

需要 `pip install --no-deps pedalboard`（0.9.26，已裝在 `lalm_uq`）。

## 7. 過程中的問題與處理

1. `denoise` 時間位移（見 §2），先修正再做實驗。
2. `trim_silence` 的 mel 距離起初約 6.4 dB，但 SI-SDR 約 117 dB：原因是殘留約 40 ms 位移。指標改為先扣除位移，對齊後為 0.01 dB。
3. `stretch+pitch` 沒有比 `time_stretch` 好：以 440 Hz 正弦確認變調方向正確，誤差來自兩次 phase vocoder。此組只算指標、未做 QA。
4. mel 指標對「把靜音底噪去掉」也會加分或扣分，不能單獨代表聽感。

## 8. 結果

### 8.1 還原程度（中位數）

| corruption | tool | n | lag-aligned mel distance dB (corrupted -> restored) | removed | SI-SDR dB (corrupted -> restored) | lag ms | dur err s |
|---|---|---|---|---|---|---|---|
| noise | denoise_adaptive | 200 | 10.89 -> 9.01 | +16% | 0.0 -> 2.1 | 0.0 | +0.000 |
| noise | denoise_ss | 200 | 10.89 -> 9.38 | +21% | 0.0 -> 4.0 | 0.0 | +0.000 |
| noise | denoise_wiener | 200 | 10.89 -> 10.59 | +16% | 0.0 -> 2.6 | 0.0 | +0.000 |
| noise | human_voice_enhance | 200 | 10.89 -> 17.36 | -58% | 0.0 -> -5.6 | 0.0 | +0.000 |
| noise | remove_bg_sound | 200 | 10.89 -> 10.63 | -3% | 0.0 -> 6.2 | 0.0 | +0.000 |
| noise | speech_enhance | 200 | 10.89 -> 13.65 | -34% | 0.0 -> -1.4 | 0.0 | +0.000 |
| pad | clipping | 200 | 15.60 -> 0.02 | +100% | -32.4 -> 55.1 | 0.4 | +0.000 |
| pad | mismatch_denoise | 200 | 15.60 -> 15.59 | +0% | -32.4 -> -32.4 | 100.8 | +10.574 |
| pad | trim_40 | 200 | 15.60 -> 0.01 | +100% | -32.4 -> 117.3 | 39.0 | +0.112 |
| pad | trim_60 | 200 | 15.60 -> 0.01 | +100% | -32.4 -> 119.8 | 44.0 | +0.112 |
| speed_x2 | change_speed | 200 | 22.00 -> 4.33 | +80% | -34.8 -> 18.0 | 0.0 | +0.000 |
| speed_x2 | mismatch_denoise | 200 | 22.00 -> 24.54 | -6% | -34.8 -> -34.6 | -147.3 | -7.407 |
| speed_x2 | stretch+pitch | 200 | 22.00 -> 10.09 | +56% | -34.8 -> -17.4 | -12.3 | +0.000 |
| speed_x2 | time_stretch | 200 | 22.00 -> 9.61 | +55% | -34.8 -> -25.5 | -9.5 | +0.000 |
| stretch_x0.5 | mismatch_denoise | 200 | 20.64 -> 19.23 | +4% | -31.2 -> -32.2 | 195.2 | +14.814 |
| stretch_x0.5 | time_stretch | 200 | 20.64 -> 5.06 | +75% | -31.2 -> -16.9 | -4.0 | +0.000 |
| stretch_x0.5 | time_stretch_hq | 200 | 20.64 -> 4.16 | +79% | -31.2 -> -15.7 | -6.6 | +0.000 |
| stretch_x2 | mismatch_denoise | 200 | 20.95 -> 23.90 | -7% | -27.8 -> -29.0 | -193.8 | -7.407 |
| stretch_x2 | time_stretch | 200 | 20.95 -> 5.98 | +71% | -27.8 -> -18.1 | -11.8 | +0.000 |
| stretch_x2 | time_stretch_hq | 200 | 20.95 -> 5.87 | +71% | -27.8 -> -18.4 | 5.2 | +0.000 |

### 8.2 干擾造成的傷害：乾淨 → 干擾後

| comparison | n | before | after | change [95% CI] | F->T / T->F | McNemar p | change in p(correct) |
|---|---|---|---|---|---|---|---|
| silence | 200 | 75.0% | 51.5% | -23.5% [-31.0%, -16.0%] | 11 / 58 | 0.000 | -0.256 [-0.312, -0.199] |
| noise | 200 | 75.0% | 68.5% | -6.5% [-11.0%, -2.0%] | 4 / 17 | 0.007 | -0.059 [-0.089, -0.029] |
| pad | 200 | 75.0% | 76.0% | +1.0% [-2.5%, +4.5%] | 8 / 6 | 0.791 | +0.004 [-0.012, +0.021] |
| stretch_x2 | 200 | 75.0% | 66.5% | -8.5% [-14.5%, -3.0%] | 10 / 27 | 0.008 | -0.101 [-0.145, -0.056] |
| stretch_x0.5 | 200 | 75.0% | 73.5% | -1.5% [-6.0%, +3.0%] | 10 / 13 | 0.678 | -0.012 [-0.042, +0.020] |
| speed_x2 | 200 | 75.0% | 71.0% | -4.0% [-9.0%, +1.0%] | 9 / 17 | 0.169 | -0.066 [-0.103, -0.031] |

### 8.3 工具效果：干擾後 → 套用工具後

`mismatch_denoise` 是對照：用與干擾無關的工具（wiener 降噪）。

| comparison | n | before | after | change [95% CI] | F->T / T->F | McNemar p | change in p(correct) |
|---|---|---|---|---|---|---|---|
| noise: denoise_ss | 200 | 68.5% | 69.0% | +0.5% [-4.0%, +5.0%] | 12 / 11 | 1.000 | -0.010 [-0.043, +0.020] |
| noise: denoise_wiener | 200 | 68.5% | 70.0% | +1.5% [-3.0%, +6.0%] | 11 / 8 | 0.648 | -0.007 [-0.038, +0.022] |
| noise: human_voice_enhance | 200 | 68.5% | 64.0% | -4.5% [-11.0%, +2.0%] | 17 / 26 | 0.222 | -0.072 [-0.118, -0.025] |
| noise: speech_enhance | 200 | 68.5% | 68.0% | -0.5% [-6.5%, +5.5%] | 19 / 20 | 1.000 | -0.027 [-0.073, +0.017] |
| noise: remove_bg_sound | 200 | 68.5% | 69.5% | +1.0% [-4.0%, +6.0%] | 14 / 12 | 0.845 | -0.011 [-0.047, +0.027] |
| pad: clipping | 200 | 76.0% | 75.0% | -1.0% [-4.5%, +2.5%] | 5 / 7 | 0.774 | -0.004 [-0.022, +0.012] |
| pad: trim_60 | 200 | 76.0% | 74.0% | -2.0% [-6.0%, +2.0%] | 6 / 10 | 0.454 | -0.004 [-0.025, +0.015] |
| pad: mismatch_denoise | 200 | 76.0% | 75.0% | -1.0% [-4.0%, +1.5%] | 3 / 5 | 0.727 | -0.002 [-0.011, +0.007] |
| stretch_x2: time_stretch | 200 | 66.5% | 65.5% | -1.0% [-6.5%, +4.5%] | 14 / 16 | 0.856 | +0.001 [-0.031, +0.035] |
| stretch_x2: time_stretch_hq | 200 | 66.5% | 63.0% | -3.5% [-8.5%, +1.5%] | 10 / 17 | 0.248 | -0.025 [-0.063, +0.011] |
| stretch_x2: mismatch_denoise | 200 | 66.5% | 63.5% | -3.0% [-8.0%, +2.5%] | 11 / 17 | 0.345 | -0.041 [-0.078, -0.006] |
| stretch_x0.5: time_stretch | 200 | 73.5% | 71.0% | -2.5% [-6.5%, +1.5%] | 6 / 11 | 0.332 | -0.032 [-0.060, -0.006] |
| stretch_x0.5: time_stretch_hq | 200 | 73.5% | 73.5% | +0.0% [-4.0%, +4.0%] | 9 / 9 | 1.000 | -0.012 [-0.041, +0.017] |
| stretch_x0.5: mismatch_denoise | 200 | 73.5% | 74.0% | +0.5% [-2.5%, +3.5%] | 5 / 4 | 1.000 | -0.019 [-0.042, +0.001] |
| speed_x2: time_stretch | 200 | 71.0% | 64.5% | -6.5% [-12.5%, -0.5%] | 13 / 26 | 0.053 | -0.061 [-0.106, -0.016] |
| speed_x2: change_speed | 200 | 71.0% | 76.5% | +5.5% [+0.5%, +10.5%] | 18 / 7 | 0.043 | +0.084 [+0.045, +0.123] |
| speed_x2: mismatch_denoise | 200 | 71.0% | 64.5% | -6.5% [-12.0%, -1.5%] | 8 / 21 | 0.024 | -0.055 [-0.088, -0.021] |

### 8.4 還原後與乾淨音訊的差距

| comparison | n | before | after | change [95% CI] | F->T / T->F | McNemar p | change in p(correct) |
|---|---|---|---|---|---|---|---|
| noise: denoise_ss | 200 | 75.0% | 69.0% | -6.0% [-10.5%, -1.5%] | 6 / 18 | 0.023 | -0.069 [-0.103, -0.036] |
| noise: denoise_wiener | 200 | 75.0% | 70.0% | -5.0% [-10.0%, +0.0%] | 7 / 17 | 0.064 | -0.066 [-0.099, -0.033] |
| noise: human_voice_enhance | 200 | 75.0% | 64.0% | -11.0% [-17.5%, -5.0%] | 10 / 32 | 0.001 | -0.131 [-0.179, -0.084] |
| noise: speech_enhance | 200 | 75.0% | 68.0% | -7.0% [-13.0%, -1.5%] | 10 / 24 | 0.024 | -0.086 [-0.130, -0.042] |
| noise: remove_bg_sound | 200 | 75.0% | 69.5% | -5.5% [-10.0%, -1.0%] | 5 / 16 | 0.027 | -0.069 [-0.102, -0.038] |
| pad: clipping | 200 | 75.0% | 75.0% | +0.0% [-2.0%, +2.0%] | 2 / 2 | 1.000 | -0.001 [-0.008, +0.006] |
| pad: trim_60 | 200 | 75.0% | 74.0% | -1.0% [-4.0%, +2.0%] | 4 / 6 | 0.754 | -0.000 [-0.017, +0.015] |
| stretch_x2: time_stretch | 200 | 75.0% | 65.5% | -9.5% [-15.5%, -3.5%] | 10 / 29 | 0.003 | -0.099 [-0.146, -0.055] |
| stretch_x2: time_stretch_hq | 200 | 75.0% | 63.0% | -12.0% [-18.5%, -6.0%] | 11 / 35 | 0.001 | -0.126 [-0.180, -0.075] |
| stretch_x0.5: time_stretch | 200 | 75.0% | 71.0% | -4.0% [-8.5%, +0.0%] | 6 / 14 | 0.115 | -0.044 [-0.076, -0.013] |
| stretch_x0.5: time_stretch_hq | 200 | 75.0% | 73.5% | -1.5% [-4.5%, +1.5%] | 3 / 6 | 0.508 | -0.024 [-0.046, -0.003] |
| speed_x2: time_stretch | 200 | 75.0% | 64.5% | -10.5% [-17.0%, -4.0%] | 13 / 34 | 0.003 | -0.127 [-0.180, -0.078] |
| speed_x2: change_speed | 200 | 75.0% | 76.5% | +1.5% [-1.5%, +4.5%] | 6 / 3 | 0.508 | +0.017 [+0.000, +0.036] |

### 8.5 依題型的正確率

| condition | all | speech (n=58) | sound (n=58) | music (n=59) | mix (n=25) | mmau | mmar |
|---|---|---|---|---|---|---|---|
| clean/none | 75.0% | 79.3% | 67.2% | 76.3% | 80.0% | 79.0% | 71.0% |
| silence/none | 51.5% | 41.4% | 53.4% | 62.7% | 44.0% | 53.0% | 50.0% |
| noise/none | 68.5% | 75.9% | 56.9% | 71.2% | 72.0% | 76.0% | 61.0% |
| noise/denoise_ss | 69.0% | 75.9% | 60.3% | 72.9% | 64.0% | 75.0% | 63.0% |
| noise/denoise_wiener | 70.0% | 72.4% | 60.3% | 74.6% | 76.0% | 77.0% | 63.0% |
| noise/human_voice_enhance | 64.0% | 65.5% | 56.9% | 71.2% | 60.0% | 70.0% | 58.0% |
| noise/speech_enhance | 68.0% | 77.6% | 53.4% | 71.2% | 72.0% | 73.0% | 63.0% |
| noise/remove_bg_sound | 69.5% | 74.1% | 53.4% | 78.0% | 76.0% | 72.0% | 67.0% |
| pad/none | 76.0% | 77.6% | 74.1% | 76.3% | 76.0% | 80.0% | 72.0% |
| pad/clipping | 75.0% | 79.3% | 69.0% | 76.3% | 76.0% | 79.0% | 71.0% |
| pad/trim_60 | 74.0% | 72.4% | 70.7% | 76.3% | 80.0% | 81.0% | 67.0% |
| stretch_x2/none | 66.5% | 67.2% | 62.1% | 74.6% | 56.0% | 74.0% | 59.0% |
| stretch_x2/time_stretch | 65.5% | 67.2% | 56.9% | 78.0% | 52.0% | 76.0% | 55.0% |
| stretch_x2/time_stretch_hq | 63.0% | 63.8% | 58.6% | 71.2% | 52.0% | 70.0% | 56.0% |
| stretch_x0.5/none | 73.5% | 79.3% | 63.8% | 79.7% | 68.0% | 81.0% | 66.0% |
| stretch_x0.5/time_stretch | 71.0% | 75.9% | 58.6% | 78.0% | 72.0% | 77.0% | 65.0% |
| stretch_x0.5/time_stretch_hq | 73.5% | 79.3% | 60.3% | 78.0% | 80.0% | 79.0% | 68.0% |
| speed_x2/none | 71.0% | 75.9% | 70.7% | 66.1% | 72.0% | 79.0% | 63.0% |
| speed_x2/time_stretch | 64.5% | 65.5% | 65.5% | 67.8% | 52.0% | 68.0% | 61.0% |
| speed_x2/change_speed | 76.5% | 79.3% | 74.1% | 74.6% | 80.0% | 81.0% | 72.0% |
| pad/mismatch_denoise | 75.0% | 79.3% | 70.7% | 74.6% | 76.0% | 81.0% | 69.0% |
| stretch_x2/mismatch_denoise | 63.5% | 60.3% | 56.9% | 78.0% | 52.0% | 71.0% | 56.0% |
| stretch_x0.5/mismatch_denoise | 74.0% | 79.3% | 63.8% | 79.7% | 72.0% | 81.0% | 67.0% |
| speed_x2/mismatch_denoise | 64.5% | 62.1% | 70.7% | 67.8% | 48.0% | 71.0% | 58.0% |

### 8.6 逐題選擇的空間

`oracle` picks the best option per question after seeing the results, so random answer flips inflate it.

| corruption | no tool | best fixed tool | oracle (tools + no_tool) | questions fixed by >= 1 tool | questions broken by >= 1 restoring tool |
|---|---|---|---|---|---|
| noise | 68.5% | 70.0% (denoise_wiener) | 81.0% | 25 | 36 |
| pad | 76.0% | 75.0% (clipping) | 80.0% | 8 | 12 |
| stretch_x2 | 66.5% | 65.5% (time_stretch) | 75.0% | 17 | 24 |
| stretch_x0.5 | 73.5% | 73.5% (time_stretch_hq) | 79.0% | 11 | 16 |
| speed_x2 | 71.0% | 76.5% (change_speed) | 83.5% | 25 | 29 |

`change_speed` 相對 `time_stretch`（speed_x2）：+12.0%，95% CI [+6.0%, +18.0%]。

### 8.7 噪音 follow-up：混回原音與文字指定分離

**動機**：文獻指出降噪的傷害主要來自處理失真，混回原音可減輕（observation adding：Iwamoto et al., Interspeech 2022；
Ochiai et al., TASLP 2024；Focus-Then-Listen, arXiv 2603.04862 對語音題用 α = 0.5）。RSA-Bench（Findings of ACL 2026）與
SEE（ACL 2026）也觀察到直接降噪常使 LALM 變差。

**設定**（三組在執行前固定）：
- `+blend05` = 0.5 × 處理後 + 0.5 × 干擾後音訊。0 dB 沿用 §3 的音檔；`noise-10` 用同一段噪音改為 −10 dB。
- `audiosep_noise`：AudioSep（base 4M steps）以文字抽出噪音，再從混音扣除。文字是**真實的噪音類別**（已知答案），所以是上限。
- QA 新增 1,048 筆，其餘設定同 §4。`build.py` 的噪音產生程式抽成 `draw_noise`，已用 5 題確認能重現原本的 0 dB 音檔。
- 執行：`systemd-run --user --unit=noise-followup --collect $PWD/followup.sh`（在 `noise_restore/` 下）。

#### A: speech, 0 dB (n=58)

clean 79.3%, silence 41.4%, noisy (no tool) 75.9%

| tool | accuracy | vs no tool | F->T / T->F | McNemar p | change in p(correct) [95% CI] |
|---|---|---|---|---|---|
| speech_enhance | 77.6% | +1.7% | 3 / 2 | 1.000 | -0.005 [-0.060, +0.052] |
| speech_enhance+blend05 | 79.3% | +3.4% | 2 / 0 | 0.500 | +0.012 [-0.018, +0.051] |
| human_voice_enhance | 65.5% | -10.3% | 1 / 7 | 0.070 | -0.077 [-0.154, -0.009] |
| human_voice_enhance+blend05 | 75.9% | +0.0% | 2 / 2 | 1.000 | -0.012 [-0.052, +0.024] |
| remove_bg_sound | 74.1% | -1.7% | 2 / 3 | 1.000 | -0.034 [-0.092, +0.023] |
| remove_bg_sound+blend05 | 72.4% | -3.4% | 1 / 3 | 0.625 | -0.022 [-0.062, +0.022] |

blend05 minus the same tool alone, averaged over the 3 tools: accuracy +3.4% [-2.3%, +8.6%], p(correct) +0.031 [-0.011, +0.073]

#### B: speech, -10 dB (n=58)

clean 79.3%, silence 41.4%, noisy (no tool) 65.5%

| tool | accuracy | vs no tool | F->T / T->F | McNemar p | change in p(correct) [95% CI] |
|---|---|---|---|---|---|
| speech_enhance | 67.2% | +1.7% | 3 / 2 | 1.000 | +0.013 [-0.038, +0.071] |
| speech_enhance+blend05 | 69.0% | +3.4% | 3 / 1 | 0.625 | +0.010 [-0.043, +0.061] |
| human_voice_enhance | 65.5% | +0.0% | 4 / 4 | 1.000 | +0.003 [-0.053, +0.058] |
| human_voice_enhance+blend05 | 67.2% | +1.7% | 1 / 0 | 1.000 | +0.004 [-0.025, +0.037] |
| remove_bg_sound | 65.5% | +0.0% | 5 / 5 | 1.000 | +0.039 [-0.046, +0.123] |
| remove_bg_sound+blend05 | 67.2% | +1.7% | 4 / 3 | 1.000 | +0.040 [-0.025, +0.105] |

blend05 minus the same tool alone, averaged over the 3 tools: accuracy +1.7% [-4.0%, +6.9%], p(correct) -0.000 [-0.047, +0.042]

#### C: sound + music, 0 dB (n=117)

clean 71.8%, silence 58.1%, noisy (no tool) 64.1%

| tool | accuracy | vs no tool | F->T / T->F | McNemar p | change in p(correct) [95% CI] |
|---|---|---|---|---|---|
| audiosep_noise | 70.1% | +6.0% | 9 / 2 | 0.065 | +0.050 [+0.013, +0.092] |
| audiosep_noise+blend05 | 70.1% | +6.0% | 7 / 0 | 0.016 | +0.031 [+0.011, +0.054] |
| denoise_ss | 66.7% | +2.6% | 10 / 7 | 0.629 | +0.002 [-0.043, +0.048] |
| denoise_ss+blend05 | 69.2% | +5.1% | 6 / 0 | 0.031 | +0.026 [+0.010, +0.043] |
| remove_bg_sound | 65.8% | +1.7% | 9 / 7 | 0.804 | -0.008 [-0.056, +0.042] |
| remove_bg_sound+blend05 | 68.4% | +4.3% | 7 / 2 | 0.180 | +0.017 [-0.003, +0.037] |

blend05 minus the same tool alone, averaged over the 3 tools: accuracy +1.7% [-3.1%, +6.3%], p(correct) +0.010 [-0.025, +0.043]

**解讀**：
- C 組（音樂 + 環境音）：AudioSep +6.0%；三種工具混回原音後 +4.3% ~ +6.0%，且幾乎沒有把對的改錯（T→F 0 / 0 / 2）。
  p(correct) 的 CI 不含 0 的有 `audiosep_noise`、`audiosep_noise+blend05`、`denoise_ss+blend05`。
- 語音題（A、B）：沒有任何組合顯著優於不處理。混回原音把 DeepFilterNet 的退步（−10.3%）拉回 0。
- 共 18 個比較，最小 p = 0.016，**校正後沒有一個顯著**（Bonferroni 門檻 0.0028）。
- 混回原音相對「同一工具單獨使用」三組都是正向（+1.7% ~ +3.4%），但 CI 都包含 0。

## 9. 結論與限制

1. **還原能力**：補無聲可完全還原；播放速度 ×2 用 `change_speed` 在 4 kHz 以下近乎無損（10 檔抽查誤差 0.2 dB）；
   保持音高的變速只能部分還原（mel 誤差減少約 71–79%），phase vocoder 的失真會留下；噪音還原很差，語音增強模型反而離原音更遠。
2. **還原工具不一定是好的工具選擇**，要同時滿足「干擾真的傷害作答」與「還原品質夠好」：
   - `speed_x2` + `change_speed`：唯一有提升的組合（+5.5%，p = 0.043，未校正；p(correct) +0.084，CI 不含 0），且回到乾淨音訊的水準。
   - `pad`：可完全還原，但補無聲沒有傷害作答，所以 `no_tool` 就夠了。
   - `stretch_x2`：有傷害（−8.5%），mel 誤差減少 71%，但答對率沒有回升。
   - `noise`：有傷害（−6.5%），五種降噪單獨使用都沒有顯著提升；DeepFilterNet 使 p(correct) 顯著下降。
     混回原音或用 AudioSep 指定移除噪音，在音樂 / 環境音題有初步正向結果（§8.7），校正後不顯著，需更多題目確認。
3. **用錯工具有代價**：`speed_x2` 用 `time_stretch`（長度對、音高錯）−6.5%。長度還原不等於內容還原。
4. **對資料集設計的意義**：由干擾類型直接指定工具（模板法）會產生不少錯誤正例，標註仍應以下游答對率為準，且要包含 `no_tool`。
5. **逐題選擇的價值尚未證實**：oracle 比最佳固定工具高 5–11%，但 oracle 是事後挑選，隨機翻轉也會推高它。
   佐證：`pad` 還原後幾乎等於原音，oracle 仍比最佳固定工具高 5%。

限制：
- 每個條件只有 200 題，約 ±5% 以內的差異測不出來；「沒有顯著提升」不等於「沒有效果」。
- 只有一個模型，且為 IQ2_M 量化；全靜音仍答對 51.5%，真正依賴音訊的題目有限，會稀釋效果。
- 還原參數為已知值，實際 agent 需要自己估計；噪音只測 0 dB，補的是純數位靜音。
- 變速干擾由 librosa 產生，其失真無法區分是來自干擾還是還原。

## 10. 復現步驟

1. 取得本日誌的程式版本（目前未提交），`source local_env.sh`，資料碟需掛載，且有 `sep_bench/raw/esc50`。
2. `$PY -m pip install --no-deps pedalboard`
3. `noise_restore/run_local.sh service 100`，完成後看 `$OUT/summary.md`。
4. Follow-up：依 §8.7 的指令執行（另需 `sep_bench` env 與 AudioSep 權重），完成後看 `$OUT/followup.md`。

## 11. 結果檔（`$DATA_ROOT/exp/noise_restore/pilot200/`）

| 檔案 | 內容 |
|---|---|
| `items.json`、`select_stats.json` | 200 題與篩選統計 |
| `corruption.json` | 每題的噪音檔、SNR、補無聲長度 |
| `<干擾>/none/`、`<干擾>/<工具>/` | 干擾後與還原後的音檔 |
| `metrics.csv` | 每檔還原指標 |
| `qa.jsonl` | 每題每條件的回答、對錯、p(correct) |
| `summary.md`、`run.log` | 彙整表、執行紀錄 |
| `noise-10/`、`noise/*+blend05/`、`noise/audiosep_noise/` | follow-up 音檔 |
| `followup.md`、`followup.log` | follow-up 結果表、執行紀錄 |
