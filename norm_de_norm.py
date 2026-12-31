"""
DONDE 归一化 / 反归一化工具

归一化：min-max 缩放到 [0, 1]
    x_norm = (x - min) / (max - min)
反归一化：
    x = min + x_norm * (max - min)

重要约定（归一化与反归一化必须严格配对）：
    * 归一化参数（每个特征的 min / max）由「某一次预处理」产生，只对同一份数据有效。
    * 参数文件会同时记录产生它的数据集身份：
          dataset / target_column / target_value / features
      反归一化前必须用 check_stats_match() 校验参数与当前数据集配置一一对应，
      不一致时不能反归一化，否则量纲错误、结果无意义。
"""

import json
import os

import pandas as pd

# 归一化参数文件名（保存在 output_dir 下）
NORM_STATS_FILENAME = "donde_norm_stats.csv"

# 参数文件列顺序：数据集身份（普通列，便于直接查看）+ 特征参数
_STATS_COLUMNS = ["dataset", "target_column", "target_value", "features",
                  "feature", "min", "max"]


# 归一化：按 features 逐列 min-max 缩放到 [0, 1]
def normalize(D: pd.DataFrame, features):
    """
    只缩放 features 指定的列，其余列保持不变。
    返回 (归一化后的 DataFrame, stats)，其中 stats = {feat: {"min": min_val, "max": max_val}}。
    max == min 的列（常数列）归一化为 0.0。
    """
    df = D.copy()
    stats = {}
    for f in features:
        min_val = df[f].min()
        max_val = df[f].max()
        if max_val > min_val:
            df[f] = (df[f] - min_val) / (max_val - min_val)
        else:
            df[f] = 0.0
        stats[f] = {"min": float(min_val), "max": float(max_val)}
    return df, stats


# 构造参数文件的数据集身份信息（与归一化时的配置一一对应）
def build_meta(dataset, target_column, target_value, features) -> dict:
    tv = target_value if isinstance(target_value, (list, tuple)) else [target_value]
    return {
        "dataset": str(dataset),
        "target_column": str(target_column),
        "target_value": [str(v) for v in tv],
        "features": [str(f) for f in features],
    }


def _loads_list(value):
    """把 CSV 里序列化的列表还原为字符串列表；解析失败返回空列表。"""
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    try:
        loaded = json.loads(str(value))
    except (TypeError, ValueError):
        return []
    return [str(v) for v in loaded] if isinstance(loaded, list) else []


def _same_dataset(saved, current) -> bool:
    """判断两个数据集是否指同一个文件：路径相同 / realpath 相同 / 文件名相同。"""
    a, b = str(saved), str(current)
    if a == b:
        return True
    try:
        if os.path.realpath(a) == os.path.realpath(b):
            return True
    except OSError:
        pass
    return os.path.basename(a) == os.path.basename(b)


# 保存归一化参数到 CSV（同时写入数据集身份信息）
# 列：dataset, target_column, target_value, features, feature, min, max
def save_stats(stats: dict, path: str, meta: dict = None):
    meta = meta or {}
    dataset = meta.get("dataset", "")
    target_column = meta.get("target_column", "")
    target_value = json.dumps(meta.get("target_value", []), ensure_ascii=False)
    features = json.dumps(meta.get("features", []), ensure_ascii=False)
    rows = [
        {"dataset": dataset, "target_column": target_column,
         "target_value": target_value, "features": features,
         "feature": f, "min": s["min"], "max": s["max"]}
        for f, s in stats.items()
    ]
    pd.DataFrame(rows, columns=_STATS_COLUMNS).to_csv(path, index=False)


# 读取归一化参数，返回 (stats, meta)
#   stats = {feature: {"min": min_val, "max": max_val}}
#   meta  = {"dataset": ..., "target_column": ..., "target_value": [...], "features": [...]}
def load_stats(path: str):
    df = pd.read_csv(path)
    stats = {}
    for row in df.itertuples(index=False):
        stats[str(row.feature)] = {"min": float(row.min), "max": float(row.max)}

    meta = {"dataset": None, "target_column": None, "target_value": [], "features": []}
    if len(df) > 0:
        first = df.iloc[0]
        if "dataset" in df.columns and not pd.isna(first["dataset"]):
            meta["dataset"] = str(first["dataset"])
        if "target_column" in df.columns and not pd.isna(first["target_column"]):
            meta["target_column"] = str(first["target_column"])
        if "target_value" in df.columns and not pd.isna(first["target_value"]):
            meta["target_value"] = _loads_list(first["target_value"])
        if "features" in df.columns and not pd.isna(first["features"]):
            meta["features"] = _loads_list(first["features"])
    return stats, meta


# 校验归一化参数与当前数据集配置是否一一对应
# 返回 (matched: bool, reason: str)；不匹配时 reason 说明差异，此时禁止反归一化
def check_stats_match(meta: dict, dataset, target_column, target_value, features):
    meta = meta or {}
    problems = []

    meta_dataset = meta.get("dataset")
    if not meta_dataset:
        problems.append("参数文件缺少 dataset 信息（可能由旧版本生成）")
    elif not _same_dataset(meta_dataset, dataset):
        problems.append(
            f"dataset 不一致（参数={meta_dataset!r}，当前={str(dataset)!r}）")

    meta_tc = meta.get("target_column")
    if str(meta_tc) != str(target_column):
        problems.append(
            f"target_column 不一致（参数={meta_tc!r}，当前={str(target_column)!r}）")

    cur_tv = target_value if isinstance(target_value, (list, tuple)) else [target_value]
    meta_tv = [str(v) for v in (meta.get("target_value") or [])]
    if sorted(meta_tv) != sorted(str(v) for v in cur_tv):
        problems.append(
            f"target_value 不一致（参数={meta_tv}，当前={[str(v) for v in cur_tv]}）")

    # features 要求顺序也一致：预处理按 features 顺序逐列裁剪后归一化，顺序影响 min/max
    meta_feats = [str(f) for f in (meta.get("features") or [])]
    cur_feats = [str(f) for f in features]
    if meta_feats != cur_feats:
        problems.append(f"features 不一致（参数={meta_feats}，当前={cur_feats}）")

    if problems:
        return False, "；".join(problems)
    return True, ""


# 反归一化单个数值：x = min + v * (max - min)
def denormalize_value(value, stat: dict):
    """stat 缺失或 value 为 NaN 时原样返回。"""
    if stat is None or pd.isna(value):
        return value
    lo, hi = stat["min"], stat["max"]
    return lo + float(value) * (hi - lo)


# 反归一化一条规则：{feat: (a, b)} -> {feat: (a_orig, b_orig)}
def denormalize_intervals(S: dict, stats: dict) -> dict:
    out = {}
    for feat, val in S.items():
        stat = stats.get(str(feat))
        if isinstance(val, (list, tuple)) and len(val) == 2:
            out[feat] = (denormalize_value(val[0], stat), denormalize_value(val[1], stat))
        else:
            out[feat] = val
    return out


# 反归一化结果表：把每个特征的 {feat}_a / {feat}_b 列还原回原始量纲
def denormalize_dataframe(df: pd.DataFrame, features, stats: dict,
                          suffix_a: str = "_a", suffix_b: str = "_b") -> pd.DataFrame:
    out = df.copy()
    for f in features:
        stat = stats.get(str(f))
        if stat is None:
            continue
        for col in (f"{f}{suffix_a}", f"{f}{suffix_b}"):
            if col in out.columns:
                out[col] = out[col].apply(lambda v, s=stat: denormalize_value(v, s))
    return out

