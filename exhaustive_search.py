import os
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# 项目配置导入（保持原逻辑）
from settings import donde_settings
from norm_de_norm import (load_stats, check_stats_match, denormalize_dataframe,
                          NORM_STATS_FILENAME)

class Config:
    """集中存放路径与优化参数"""
    DATA_DIR = donde_settings["output_dir"]
    SAMPLINGS_CSV = os.path.join(DATA_DIR, "donde_sampling.csv")
    NORM_STATS_CSV = os.path.join(DATA_DIR, NORM_STATS_FILENAME)
    OUTPUT_DIR = donde_settings["output_dir"]
    FEATURES = tuple(donde_settings["features"])
    DATASET = donde_settings["dataset"]
    TARGET_COLUMN = donde_settings["target_column"]
    TARGET_VALUE = list(donde_settings["target_value"])
    R_COLS = ("r1", "r2")
    ALPHAS = [
        0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05,
        0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.1,
        0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6,
        0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1,
        1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5, 1.55, 1.6,
        1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0, 2.05, 2.1,
        2.15, 2.2, 2.25, 2.3, 2.35, 2.4, 2.45, 2.5, 2.55, 2.6,
        2.65, 2.7, 2.75, 2.8, 2.85, 2.9, 2.95, 3.0, 3.05, 3.1,
        3.15, 3.2, 3.25, 3.3, 3.35, 3.4, 3.45, 3.5, 3.55, 3.6,
        3.65, 3.7, 3.75, 3.8, 3.85, 3.9, 3.95, 4.0, 4.05, 4.1,
        4.15, 4.2, 4.25, 4.3, 4.35, 4.4, 4.45, 4.5, 4.55, 4.6,
        4.65, 4.7, 4.75, 4.8, 4.85, 4.9, 4.95, 5.0,
        5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 6.0,
        6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9, 7.0,
        7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9, 8.0,
        8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8, 8.9, 9.0,
        9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9, 10.0
    ]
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

    # 反归一化：把区间端点从 [0, 1] 还原回原始量纲。
    # 归一化参数只对产生它的那份数据集/配置有效，必须先校验与当前配置一一对应，
    # 不一致时拒绝反归一化（保持归一化值），避免用错参数得到错误量纲的结果。
    if os.path.exists(cfg.NORM_STATS_CSV):
        stats, meta = load_stats(cfg.NORM_STATS_CSV)
        matched, reason = check_stats_match(
            meta, cfg.DATASET, cfg.TARGET_COLUMN, cfg.TARGET_VALUE, cfg.FEATURES)
        if not matched:
            print(f"⚠️ 归一化参数与当前数据集配置不匹配，跳过反归一化"
                  f"（输出保持归一化量纲）: {reason}")
        else:
            missing = [str(f) for f in cfg.FEATURES if str(f) not in stats]
            if missing:
                print(f"⚠️ 归一化参数缺少特征 {missing}，这些特征保持归一化量纲")
            df = denormalize_dataframe(df, cfg.FEATURES, stats)
            print(f"🔄 已按数据集 {os.path.basename(str(cfg.DATASET))} 的归一化参数"
                  f"反归一化区间端点为原始量纲: {cfg.NORM_STATS_CSV}")
    else:
        print(f"⚠️ 未找到归一化参数文件: {cfg.NORM_STATS_CSV}，跳过反归一化")

    # 预计算特征打印列（仅区间端点列）
    feature_cols = [c for c in df.columns
                    if (c.endswith("_a") or c.endswith("_b"))
                    and any(str(f) in c for f in cfg.FEATURES)]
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