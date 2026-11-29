"""
重新產生 outputs/fixed_v2/results_A.json，加入 attack_fnr 欄位。

不重新訓練，只載入 outputs/fixed/*_best.pt 重跑 Direction A 的推論評估
（沿用 run_eval_v2.py 的資料切分與流程，僅執行 Direction A，不動 B/C/D 的結果檔）。

用法：
  python run_eval_direction_a_fnr.py
"""
import logging
from pathlib import Path

from config import Config
from run_eval_v2 import prepare_data, eval_direction_a, _save, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = "outputs/fixed_v2"

    set_seed(cfg.seed)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    logger.info("Loading data (same splits as training)...")
    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    a = eval_direction_a(df_train, df_val, df_test, cfg, vocab_sizes)
    _save({"A": a}, cfg, "A")

    logger.info("\n=== Direction A Attack FNR (binary) ===")
    for name, m in a.items():
        logger.info(f"  {name:12s}  Attack_F1={m['attack_f1']:.4f}  Attack_FNR={m['attack_fnr']:.4f}")


if __name__ == "__main__":
    main()
