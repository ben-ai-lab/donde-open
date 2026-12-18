import os
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# 项目配置导入（保持原逻辑）
from settings import donde_settings

class Config:
    """集中存放路径与优化参数"""
    DATA_DIR = donde_settings["output_dir"]
    SAMPLINGS_CSV = os.path.join(DATA_DIR, "donde_sampling.csv")
    OUTPUT_DIR = donde_settings["output_dir"]
    FEATURES = tuple(donde_settings["features"])
    R_COLS = ("r1", "r2")
    ALPHAS = [
        0.005, 0.01, 0.02, 0.05, 0.07,
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
        1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9,
        2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9,
        3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9,
        4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9,
        5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9,
        6.0, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9,
        7.0, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9,
        8.0, 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8, 8.9,
        9.0, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9,
        ]
    # [
    #     0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    #     1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9,
    #     2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9,
    #     3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9,
    #     4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9,
    #     5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9,
    #     6.0, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9,
    #     7.0, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9,
    #     8.0, 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8, 8.9,
    #     9.0, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9,
    #     10.0
    #     ]
    # [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    TOPK = 1
    VERBOSE = True

def search_best_rows(df: pd.DataFrame, alpha: float, top_k: int, verbose: bool, feature_cols: list) -> pd.DataFrame:
    """高效计算 Score 并返回 Top-K 行"""
    r1, r2 = df["r1"].values, df["r2"].values
    a2 = alpha ** 2
    # 向量化计算 + 1e-9 防除零
    # scores = alpha * r1 + (1 - alpha) * r2
    scores = ((1 + a2) * r1 * r2) / (a2 * r1 + r2 + 1e-9)
    
    # O(N log K) 高效取 Top-K，避免全量排序
    top_idx = pd.Series(scores, index=df.index).nlargest(top_k).index
    top = df.loc[top_idx].copy()
    top["score"] = scores[top_idx]
    top["objective"] = 1.0 - top["score"]

    if verbose:
        print(f"✅ alpha={alpha:.3f} | 从 {len(df)} 条记录中选出 Top-{top_k} 行")
        out_cols = [c for c in feature_cols + ["r1", "r2", "score", "objective"] if c in top.columns]
        print(top[out_cols])

    return top

def main(alphas=None, topk=0, input_path=None):
    cfg = Config
    csv_path = input_path or cfg.SAMPLINGS_CSV
    alphas = alphas or cfg.ALPHAS
    top_k = topk or cfg.TOPK

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"未找到CSV文件: {csv_path}")

    # 🔑 核心优化：仅读取一次数据
    df = pd.read_csv(csv_path)
    if not set(cfg.R_COLS).issubset(df.columns):
        raise ValueError(f"CSV缺少必要列: {cfg.R_COLS}")

    # 预计算特征打印列
    feature_cols = [c for c in df.columns if any(f in c for f in cfg.FEATURES)]
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    print(f"🚀 启动 search 优化算法 | CSV: {csv_path} | alphas={alphas} | top_k={top_k}")

    all_results = []
    for alpha in alphas:
        res = search_best_rows(df, alpha, top_k, cfg.VERBOSE, feature_cols)
        res["alpha"] = alpha
        all_results.append(res)

    if all_results:
        total = pd.concat(all_results, ignore_index=True)
        # 将 alpha 移至首列
        cols = ["alpha"] + [c for c in total.columns if c != "alpha"]
        total = total[cols]
        
        out_path = os.path.join(cfg.OUTPUT_DIR, "moo_search.csv")
        total.to_csv(out_path, index=False)
        print(f"💾 已保存所有结果到: {out_path} (共 {len(total)} 行)")

if __name__ == "__main__":
    main()