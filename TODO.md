依照下列要求修改TOOL-USE uq實驗：
目前的uq實驗只會提供tool-use過後的audio給LALM，請使其也能同時將原始音檔輸入LALM。可使用類似 "after applying tool [], the audio is:[]"的方式提供，請再參考上下文或其他agent確定最佳的context。
完成後，請使其能進行三種實驗
1. 僅提供tool-use後的audio
2. 提供tool-use前以及後的audio
3. 提供tool-use前以及後的audio，且將此project之agent context同樣加入提供給LALM

預設跑在量化版本的qwen3 omni，使用最近產生的50k dataset。先不要開始實驗。

狀態（2026-12-23）：已完成。三種實驗皆已在 50k 上跑完，方法與結果見 `experiment_logs/2026-12-23_qwen3_tool_context_uq.md`；cluster bf16 1k 驗證見同一份日誌 §10。
