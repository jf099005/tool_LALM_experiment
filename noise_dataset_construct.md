# Audio-to-Audio 工具選擇資料集:方向摘要

## 目標

給定音訊與問題,模型從一組 audio-to-audio 工具中**單次選擇**一個,或選 `no_tool`。處理後的音訊交給凍結的 LALM 作答。

**核心原則:** 工具標註看下游答對率是否提升,不看加了哪種干擾。

## 可能方向

### 1. 干擾音訊
- 混合類:環境噪音、語音/非語音混合、語者重疊
- 時間類:補無聲、變速、隨機遮蔽
- 訊號類:變調、殘響、音量、削波、壓縮
- 排除會改變答案的組合,例如 BPM 題不可變速

### 2. 候選工具
- 降噪、去殘響
- 語音/非語音分離、語者分離
- 裁靜音、音量正規化
- 反向變調、反向變速
- `no_tool`

### 3. 產生 QA-tool pair
- **窮舉法(建議):** 每題跑過所有工具,答對率明顯提升者為正例
- **模板法(對照組):** 由干擾類型直接指定工具
- **同音訊、不同問題:** 避免選擇器只學會辨認干擾
- 保留工具的真實輸出,不可換成乾淨音訊

### 4. 訓練選擇器
- 分類器或 SFT
- GRPO,以「用工具 - 不用工具」的答對率差為 reward
- 以 LALM hidden state 訓練小型 MLP

### 5. 評測
- 測試集:MMAU test-mini、MMAR 的乾淨版與干擾版,**不可用於訓練**
- 對照:不用工具、固定最佳工具、模板法、每題最佳工具(oracle)、全靜音
- 指標:準確率、恢復率、修正數/破壞數、乾淨音訊退步幅度

## 第一步

先用約 200 題非 MMAU/MMAR 的資料做先導實驗,干擾選語音/非語音混合、補無聲、環境噪音。確認以下兩點後再擴充:

1. oracle 明顯優於不用工具,代表工具救得回來。
2. oracle 明顯優於固定最佳工具,代表值得逐題選擇。

**完成後停下回報。**

## 已知風險

- 降噪常讓 LALM 更差,不可預設有效。
- MMAU 有不少題目不聽音訊也能答對,需要全靜音對照。
- 「逐題選音訊轉換」已有前作;本題的差異在於修復音訊,以及判斷何時不該處理。

## 論文清單

標 arXiv 者未查到錄取資訊。

### 工具增強與音訊 agent
- AuTAgent: A Reinforcement Learning Framework for Tool-Augmented Audio Reasoning (ICML 2026)
- Hear, Invoke, and Understand: A Skill-Calling Multimodal Agent for Large Audio Language Models (SpeechAgent-R, arXiv 2608.01881)
- Thinking with Sound: Audio Chain-of-Thought Enables Multimodal Reasoning in Large Audio-Language Models (arXiv 2509.21749;ICLR 2026 撤稿)
- Adaptive Perturbation Selection for Contrastive Audio Decoding (arXiv 2607.00247)
- AudioToolAgent: An Agentic Framework for Audio-Language Models (arXiv 2510.02995)
- Audio-Maestro: Enhancing Large Audio-Language Models with Tool-Augmented Reasoning (arXiv 2510.11454)
- AudioRouter: Data Efficient Audio Understanding via RL Based Dual Reasoning (arXiv 2602.10439)
- Think2Listen: Evidence-Centric Learning for Agentic Audio Understanding with LALMs (arXiv 2611.21083)
- Audio-Mind: An Auditable Agentic Framework for Audio Understanding (arXiv 2605.28480)
- EChO-Agent: Evidence Chain Orchestration Agent for Audio Reasoning (arXiv 2606.15141)
- SONATINE: Spatial Audio Understanding via Tool-Integrated Reasoning in Audio LLMs (arXiv 2612.10637)

### Benchmark
- MMAU: A Massive Multi-Task Audio Understanding and Reasoning Benchmark (ICLR 2025)
- MMAR: A Challenging Benchmark for Deep Reasoning in Speech, Audio, Music, and Their Mix (NeurIPS 2025 D&B)
- MMAU-Pro: A Challenging and Comprehensive Benchmark for Holistic Evaluation of Audio General Intelligence (AAAI 2026)

### 干擾、穩健性與靜音
- SEE: Signal Embedding Energy for Quantifying Noise Interference in Large Audio Language Models (ACL 2026)
- RSA-Bench: Benchmarking Audio Large Models in Real-World Acoustic Scenarios (Findings of ACL 2026)
- Investigating Faithfulness in Large Audio Language Models (Interspeech 2026)
- Measuring Audio's Impact on Correctness: Audio-Contribution-Aware Post-Training of Large Audio Language Models (ICLR 2026)
- When Silence Matters: The Impact of Irrelevant Audio on Text Reasoning in Large Audio-Language Models (ICASSP 2026)
- AudioTrust: Benchmarking the Multifaceted Trustworthiness of Audio Large Language Models (ICLR 2026)
- VoiceBench: Benchmarking LLM-Based Voice Assistants (TACL 2026)
- Speech Robust Bench: A Robustness Benchmark For Speech Recognition (ICLR 2025)
- Large Language Models are Efficient Learners of Noise-Robust Speech Recognition (ICLR 2024)
- Jailbreak-AudioBench: In-Depth Evaluation and Analysis of Jailbreak Threats for Large Audio Language Models (NeurIPS 2025 D&B)
- Audio Jailbreak: An Open Comprehensive Benchmark for Jailbreaking Large Audio-Language Models (AJailBench, ACL 2026)
- EchoDistill: Robust Large Audio Language Models via Noisy-to-Clean Self-Distillation (arXiv 2605.23954)
- AnchorPrompt: Self-Distilled Soft Prompts for Robust Audio-Language Models (arXiv 2610.00706)
- MRMAD: A Multi-Round Multi-Audio Benchmark for Evaluating Acoustic Degradation Perception in Large Audio-Language Models (arXiv 2608.22236)
- Do LLM Decoders Listen Fairly? Benchmarking How Language Model Priors Shape Bias in Speech Recognition (arXiv 2604.21276)
- DASS: Distilled Audio State Space Models (Audio NIAH, arXiv 2407.04082)

### 前端降噪與分離的效果
- Focus Then Listen: An Empirical Study of Plug-and-Play Audio Enhancer for Noise-Robust Large Audio Language Models (ICML 2026 Workshop on Machine Learning for Audio)
- When De-noising Hurts: A Systematic Study of Speech Enhancement Effects on Modern Medical ASR Systems (arXiv 2512.17562)