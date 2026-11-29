# CPU (single-thread) Edge-Deployment Benchmark (2026-08-28)

> 生成自 `run_cpu_edge_benchmark.py`。回應 B7：全文延遲數字原本只有 GPU
> (RTX 5060, batch=64)，本機無實體 Raspberry Pi，改用單執行緒 CPU 推論
> 作為資源受限邊緣裝置的代理指標，單一 session（batch=1）合成輸入，
> 5 次 warmup + 200 次量測取平均，forward pass only。

| 模型 | 參數量 | Checkpoint 大小 (MB) | CPU 單執行緒延遲 (ms/request) | 對照：GPU batch=64 (docx 既有數字, ms/request) |
|---|---|---|---|---|
| LSTM | 263,503 | 1.009 | 0.3785 | 0.012 |
| Transformer | 826,191 | 3.179 | 0.8092 | 0.029 |
| GNN | 106,319 | 0.412 | 0.3123 | 0.01 |

## 解讀（依實際數字填寫，先看數字再判斷方向）

- 這是單一 session（batch=1）在單執行緒 CPU 上的延遲，不是 GPU batch=64
  的攤提延遲，兩者量級不能直接相除比較倍數——但可以用來說明「即使在
  遠比 GPU 受限的單執行緒 CPU 上，單筆延遲是否仍在毫秒等級」。
- 若 CPU 單執行緒延遲仍在個位數毫秒等級，可支持 V-A 的「消費電子邊緣可行性」
  論述；若明顯超過（例如 Transformer 若參數量較大導致延遲上升到數十毫秒），
  V-A 的 hedge 語句不能完全拿掉，需要如實反映。
- 這不是實體 Raspberry Pi 實測，只是 TODO 建議的替代方案（限制單執行緒的
  CPU）；若要更接近真實邊緣裝置，仍建議在實體 Pi 4/5 上覆核。

本檔案不含最終結論判斷——請先核對實際數字再寫入論文。