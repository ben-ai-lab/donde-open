"""
do_co_only 的支撑逻辑（独立维护）。

包含：路径常量、默认值、配置校验、以及 do-co 专用的配置构建函数。
用户一般不需要改本文件；用户只需要填 settings.py 里的 USER_CONFIG 字典。

本脚本只支持 do-co（连续数值区间）算子，因此：
  * do 由 features 个数自动补全为 do-co，用户无需填写；
  * relevance / obs 恒为 rr / yes。

======================================================================
一、算子 do-co
======================================================================
连续数值：在特征值域上生成区间规则 (a, b)。
需要 OBS（最优子空间锚点），属于 RR 阶段。

======================================================================
二、分区方式 partitioning
======================================================================
- "equal"         等宽分区：按数值范围等分。
- "proportional"  等频分区：按样本分位数切分，OBS 左右两侧分别切；
                  分区数 ≈ (样本数) ** (1 / 剩余维数)，由 num_partitions_coef 缩放。
                  recursive 入口会逐层用 feat_level 重算分区数。

======================================================================
三、采样方式 sampling
======================================================================
- "exhaustive"  穷举：返回全部候选规则。
- "random"      随机无放回抽样，条数 = min(sample_size, 候选数)。
- "importance"  按 lpv 的重要性采样，输出 ≤ sample_size 条。
- "precise"     入口别名：等价于 partitioning="proportional" + sampling="exhaustive"。

======================================================================
四、缺失值（NaN）
======================================================================
配置层不处理缺失值；建议在进入算法前自行清洗。
======================================================================
"""

from pathlib import Path

import pandas as pd

# 以本文件位置反推数据/输出目录，避免依赖运行时工作目录
_ROOT = Path(__file__).resolve().parent
_DATASET_DIR = _ROOT / "datasets"
_OUTPUT_DIR = str(_ROOT / "tmp") + "/"

# 本脚本只处理连续特征
DO_METHOD = "do-co"

# 可选项清单（供校验与查阅）
PARTITIONING_METHODS = ("single", "equal", "proportional")
SAMPLING_METHODS = ("precise", "exhaustive", "random", "importance")

# 用户不填时的默认值
_DEFAULTS = {
    "num_partitions_coef": 1,
    "partitioning": "proportional",
    "sampling": "exhaustive",
    "nobs_partition_method": "equal",
    "nobs_num_partitions": [2, 3, 4, 5, 6, 7, 8],
    "nobs_r1_thre": [1.0],
    "nobs_r2_thre": [0.05],
    "relaxation_epsilon": 0.1,
    "sample_size": 100000,
    "do_mc_left": 0.0,
    "do_mc_right": 100.0,
    "output_dir": _OUTPUT_DIR,
}


def _value_in_series(series, value):
    """判断目标值是否真实存在于某一列（兼容数值 1 与 1.0、字符串两类写法）。"""
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return bool((series.astype(str) == str(value)).any())
    numeric = pd.to_numeric(series, errors="coerce")
    return bool(((numeric - fv).abs() < 1e-9).any())


def validate_settings(cfg, check_data=True):
    """校验配置；有错立即抛 ValueError，而不是运行到一半才失败。"""
    required = (
        "dataset", "target_column", "target_value", "features", "do",
        "relevance", "obs", "partitioning", "sampling", "num_partitions_coef",
        "nobs_r1_thre", "nobs_r2_thre", "output_dir",
    )
    for key in required:
        if key not in cfg:
            raise ValueError(f"配置缺少必需项: {key!r}")

    features = list(cfg["features"])
    if not features:
        raise ValueError("features 不能为空")
    if len(set(features)) != len(features):
        raise ValueError(f"features 存在重复项: {features}")

    do_list = list(cfg["do"])
    if len(do_list) != len(features):
        raise ValueError(f"do 长度({len(do_list)})与 features 长度({len(features)})不一致")
    bad_do = [d for d in do_list if d != DO_METHOD]
    if bad_do:
        raise ValueError(f"do_co_only 只支持 {DO_METHOD!r}，当前含: {bad_do}")

    # 与 features 逐项对齐的列表，长度必须一致（None 表示该特征不启用）
    for key in ("relevance", "obs", "k", "at_least_k", "constraints"):
        seq = cfg.get(key)
        if seq is not None and len(seq) != len(features):
            raise ValueError(f"{key} 长度({len(seq)})与 features 长度({len(features)})不一致")

    if cfg["partitioning"] not in PARTITIONING_METHODS:
        raise ValueError(
            f"不支持的 partitioning: {cfg['partitioning']!r}，可选: {PARTITIONING_METHODS}")
    if cfg["sampling"] not in SAMPLING_METHODS:
        raise ValueError(f"不支持的 sampling: {cfg['sampling']!r}，可选: {SAMPLING_METHODS}")

    try:
        coef = float(cfg["num_partitions_coef"])
    except (TypeError, ValueError):
        raise ValueError(f"num_partitions_coef 必须是数值，当前: {cfg['num_partitions_coef']!r}")
    if coef <= 0:
        raise ValueError(f"num_partitions_coef 必须 > 0，当前: {coef}")

    for key in ("nobs_r1_thre", "nobs_r2_thre"):
        seq = cfg[key]
        if not isinstance(seq, (list, tuple)) or len(seq) == 0:
            raise ValueError(f"{key} 必须是非空列表")
        for v in seq:
            if not (0.0 <= float(v) <= 1.0):
                raise ValueError(f"{key} 的取值必须在 [0, 1]，当前含: {v!r}")

    seq = cfg.get("nobs_num_partitions", [])
    if not isinstance(seq, (list, tuple)) or len(seq) == 0:
        raise ValueError("nobs_num_partitions 必须是非空列表")
    if any(int(v) < 1 for v in seq):
        raise ValueError(f"nobs_num_partitions 的取值必须 >= 1，当前: {seq}")

    if not str(cfg["output_dir"]).strip():
        raise ValueError("output_dir 不能为空")

    if not check_data:
        return True

    dataset = Path(cfg["dataset"])
    if not dataset.exists():
        raise ValueError(f"数据集不存在: {dataset}")

    columns = pd.read_csv(dataset, nrows=0).columns.tolist()
    if cfg["target_column"] not in columns:
        raise ValueError(
            f"target_column {cfg['target_column']!r} 不在数据集列中，实际列: {columns}")
    missing_features = [f for f in features if f not in columns]
    if missing_features:
        raise ValueError(f"features 中的列不存在: {missing_features}，实际列: {columns}")

    if cfg["target_column"] in features:
        raise ValueError(
            f"target_column {cfg['target_column']!r} 不能同时出现在 features 中")

    feat_df = pd.read_csv(dataset, usecols=features)
    bad_numeric = [f for f in features
                   if pd.to_numeric(feat_df[f], errors="coerce").notna().sum() == 0]
    if bad_numeric:
        raise ValueError(
            f"以下特征无法转为数值（do-co 只接受连续数值）: {bad_numeric}")

    target_values = cfg["target_value"]
    if not isinstance(target_values, (list, tuple)):
        target_values = [target_values]
    if len(target_values) == 0:
        raise ValueError("target_value 不能为空")

    target_series = pd.read_csv(dataset, usecols=[cfg["target_column"]])[cfg["target_column"]]
    absent = [v for v in target_values if not _value_in_series(target_series, v)]
    if absent:
        preview = list(pd.unique(target_series.dropna()))[:10]
        raise ValueError(
            f"target_value 中的值在列 {cfg['target_column']!r} 中不存在: {absent}；"
            f"该列实际取值示例: {preview}")

    return True


def make_settings(dataset, target_column, target_value, features, do=None,
                  check_data=True, **overrides):
    """构建完整配置；do 缺省时为 do-co，relevance/obs 自动填充。"""
    if isinstance(target_value, (str, int, float)):
        target_value = [target_value]
    features = list(features)
    do = list(do) if do is not None else [DO_METHOD] * len(features)

    cfg = {
        "dataset": str(dataset),
        "target_column": target_column,
        "target_value": list(target_value),
        "features": features,
        "do": do,
        "relevance": ["rr"] * len(features),
        "obs": ["yes"] * len(features),
        "constraints": [None] * len(features),
        "k": [None] * len(features),
        "at_least_k": [None] * len(features),
        "calibrate": [None],
    }
    cfg.update(_DEFAULTS)
    cfg.update(overrides)
    validate_settings(cfg, check_data=check_data)
    return cfg


def build_config(dataset, target_column, target_value, features, **overrides):
    """do 固定为 do-co，其余交给 make_settings 补默认值并校验。"""
    features = list(features)
    return make_settings(
        dataset=dataset,
        target_column=target_column,
        target_value=target_value,
        features=features,
        do=[DO_METHOD] * len(features),
        **overrides,
    )


def make_settings_do_co_only(dataset, target_column, target_value, features,
                             check_data=True, **overrides):
    """兼容旧写法：显式传 4 项参数。"""
    return build_config(
        dataset=dataset,
        target_column=target_column,
        target_value=target_value,
        features=features,
        check_data=check_data,
        **overrides,
    )
