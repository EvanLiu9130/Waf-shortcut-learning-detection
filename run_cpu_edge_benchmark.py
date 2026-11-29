"""
run_cpu_edge_benchmark.py — B7: 邊緣裝置延遲/參數量/記憶體代理實測（2026-08-28）

背景：
  TODO_v5審稿問題_2026-08-28.md §B7：V-A 邊緣部署節論證全靠 GPU（RTX 5060）延遲
  數字，全文沒有任何 CPU / 樹莓派等邊緣裝置的實測。本機沒有實體 Raspberry Pi，改用
  TODO 建議的替代方案：限制單執行緒的 CPU 推論（torch.set_num_threads(1) +
  device='cpu'），作為資源受限邊緣裝置的代理指標。

做法：
  不重新訓練、不重新跑資料前處理管線（避免不必要的 10M 列 Kaggle 重新載入）。
  直接載入 outputs/fixed/{LSTM,Transformer,GNN}_best.pt 三個 Direction A checkpoint，
  從 checkpoint 的 embedding 權重形狀自動還原 vocab_sizes（確保與訓練時完全一致，
  不用猜測或重新 fit DataPreprocessor），建構單一 session（L=10）的合成輸入
  （張量形狀與 data/dataset.py 的 TrafficSessionDataset/GNNSessionDataset 完全一致，
  GNN 的 edge_index 比照 GNNSessionDataset 的時序邊+url_depth相似邊規則建構），
  在單執行緒 CPU 上量測單一 session 的推論延遲（5 次 warmup + 200 次量測取平均），
  並回報參數量與 checkpoint 檔案大小（MB）。

不修改任何既有結果檔案或 checkpoint。

輸出：
  outputs/validation/cpu_edge_benchmark.json
  outputs/validation/cpu_edge_benchmark_summary.md

用法：
  "/c/Users/user/rtx5060_env/Scripts/python.exe" run_cpu_edge_benchmark.py
"""
import json
import time
from pathlib import Path

import torch

from config import Config
from models import LSTMDetector, GNNDetector, TransformerDetector

OUT_DIR = Path("outputs/validation")
CKPT_DIR = Path("outputs/fixed")
SESSION_LEN = 10
N_WARMUP = 5
N_ITERS = 200


def vocab_sizes_from_ckpt(sd: dict) -> list[int]:
    """models/*.py 內部用 nn.Embedding(vocab_size + 1, ...)，checkpoint 裡存的
    embedding 列數已經是 vocab_size+1，這裡要還原成建構子期待的原始 vocab_size。"""
    sizes = []
    i = 0
    while f"embeddings.{i}.weight" in sd:
        sizes.append(sd[f"embeddings.{i}.weight"].shape[0] - 1)
        i += 1
    return sizes


def build_seq_input(cfg: Config, vocab_sizes: list[int]):
    x_cont = torch.randn(1, SESSION_LEN, cfg.n_cont, dtype=torch.float32)
    x_cat = torch.stack([
        torch.randint(0, v, (SESSION_LEN,), dtype=torch.long) for v in vocab_sizes
    ], dim=1).unsqueeze(0)  # (1, L, n_cat)
    return x_cont, x_cat


def build_gnn_input(cfg: Config, vocab_sizes: list[int]):
    n = SESSION_LEN
    x_cont = torch.randn(n, cfg.n_cont, dtype=torch.float32)
    x_cat = torch.stack([
        torch.randint(0, v, (n,), dtype=torch.long) for v in vocab_sizes
    ], dim=1)  # (n, n_cat)

    # 時序邊（跟 GNNSessionDataset 一致）
    src = list(range(n - 1))
    dst = list(range(1, n))
    # url_depth 相似邊：合成資料用 depths 循環 0-3 模擬真實 session 的部分重複深度
    depths = [i % 4 for i in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and depths[i] == depths[j]:
                src.append(i)
                dst.append(j)
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    batch = torch.zeros(n, dtype=torch.long)
    return x_cont, x_cat, edge_index, batch


def benchmark_model(name: str, model_cls, is_gnn: bool, cfg: Config):
    ckpt_path = CKPT_DIR / f"{name}_best.pt"
    sd = torch.load(ckpt_path, map_location="cpu")
    vocab_sizes = vocab_sizes_from_ckpt(sd)

    model = model_cls(cfg, vocab_sizes)
    model.load_state_dict(sd)
    model.to("cpu")
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    file_size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    if is_gnn:
        x_cont, x_cat, edge_index, batch = build_gnn_input(cfg, vocab_sizes)
        def _forward():
            with torch.no_grad():
                model(x_cont, x_cat, edge_index, batch)
    else:
        x_cont, x_cat = build_seq_input(cfg, vocab_sizes)
        def _forward():
            with torch.no_grad():
                model(x_cont, x_cat)

    for _ in range(N_WARMUP):
        _forward()

    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        _forward()
    elapsed = time.perf_counter() - t0
    ms_per_request = (elapsed / N_ITERS) * 1000

    return {
        "n_params": n_params,
        "checkpoint_mb": round(file_size_mb, 3),
        "cpu_1thread_ms_per_request": round(ms_per_request, 4),
        "n_iters": N_ITERS,
    }


def main():
    torch.set_num_threads(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    cfg.device = "cpu"

    results = {}
    for name, model_cls, is_gnn in [
        ("LSTM", LSTMDetector, False),
        ("Transformer", TransformerDetector, False),
        ("GNN", GNNDetector, True),
    ]:
        r = benchmark_model(name, model_cls, is_gnn, cfg)
        results[name] = r
        print(f"[{name}] params={r['n_params']:,}  ckpt={r['checkpoint_mb']}MB  "
              f"CPU(1-thread)={r['cpu_1thread_ms_per_request']}ms/request")

    out_json = OUT_DIR / "cpu_edge_benchmark.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    gpu_ref = {"LSTM": 0.012, "Transformer": 0.029, "GNN": 0.01}  # from existing docx text, <0.01 for GNN treated as 0.01 ceiling
    lines = [
        "# CPU (single-thread) Edge-Deployment Benchmark (2026-08-28)",
        "",
        "> 生成自 `run_cpu_edge_benchmark.py`。回應 B7：全文延遲數字原本只有 GPU",
        "> (RTX 5060, batch=64)，本機無實體 Raspberry Pi，改用單執行緒 CPU 推論",
        "> 作為資源受限邊緣裝置的代理指標，單一 session（batch=1）合成輸入，",
        "> 5 次 warmup + 200 次量測取平均，forward pass only。",
        "",
        "| 模型 | 參數量 | Checkpoint 大小 (MB) | CPU 單執行緒延遲 (ms/request) | 對照：GPU batch=64 (docx 既有數字, ms/request) |",
        "|---|---|---|---|---|",
    ]
    for name in ["LSTM", "Transformer", "GNN"]:
        r = results[name]
        lines.append(
            f"| {name} | {r['n_params']:,} | {r['checkpoint_mb']} "
            f"| {r['cpu_1thread_ms_per_request']} | {gpu_ref[name]} |"
        )
    lines += [
        "",
        "## 解讀（依實際數字填寫，先看數字再判斷方向）",
        "",
        "- 這是單一 session（batch=1）在單執行緒 CPU 上的延遲，不是 GPU batch=64",
        "  的攤提延遲，兩者量級不能直接相除比較倍數——但可以用來說明「即使在",
        "  遠比 GPU 受限的單執行緒 CPU 上，單筆延遲是否仍在毫秒等級」。",
        "- 若 CPU 單執行緒延遲仍在個位數毫秒等級，可支持 V-A 的「消費電子邊緣可行性」",
        "  論述；若明顯超過（例如 Transformer 若參數量較大導致延遲上升到數十毫秒），",
        "  V-A 的 hedge 語句不能完全拿掉，需要如實反映。",
        "- 這不是實體 Raspberry Pi 實測，只是 TODO 建議的替代方案（限制單執行緒的",
        "  CPU）；若要更接近真實邊緣裝置，仍建議在實體 Pi 4/5 上覆核。",
        "",
        "本檔案不含最終結論判斷——請先核對實際數字再寫入論文。",
    ]
    (OUT_DIR / "cpu_edge_benchmark_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {out_json}")
    print(f"-> {OUT_DIR / 'cpu_edge_benchmark_summary.md'}")


if __name__ == "__main__":
    main()
