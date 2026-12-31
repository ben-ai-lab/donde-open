"""
DONDE - do-co（连续数值区间）独立脚本

仅实现 do-co 算子：所有特征均视为连续数值，不处理离散特征。
自包含实现，不 import recursive_sampling 中的任何函数，仅读取 settings 配置。
"""

import os
import random
import numpy as np
import pandas as pd
from itertools import product
from typing import Dict, List, Tuple, Union

from settings import donde_settings
from norm_de_norm import normalize, save_stats, build_meta, NORM_STATS_FILENAME

np.random.seed(42)

# 配置默认值（与 recursive_sampling 保持一致）
DONDE_SETTINGS = {
    "nobs_partition_method": donde_settings.get("nobs_partition_method", "equal"),
    "nobs_num_partitions": donde_settings.get("nobs_num_partitions", [2, 3, 4, 5, 6, 7, 8]),
    "nobs_r1_thre": donde_settings.get("nobs_r1_thre", [0.1]),
    "nobs_r2_thre": donde_settings.get("nobs_r2_thre", [0.01]),
    "relaxation_epsilon": donde_settings.get("relaxation_epsilon", 0.1),
    "sample_size": donde_settings.get("sample_size", 1000),
    "num_partitions_coef": donde_settings.get("num_partitions_coef", 1),
    "partitioning": donde_settings.get("partitioning", "proportional"),
    "sampling": donde_settings.get("sampling", "exhaustive"),
}
DONDE_SETTINGS.update(donde_settings)

# 本脚本只有 do-co 一种算子，do 配置可省略；省略时按 features 个数自动补全
DONDE_SETTINGS["do"] = DONDE_SETTINGS.get("do") or ["do-co"] * len(DONDE_SETTINGS["features"])


# 读取数据，并校验特征列均为连续数值
def read_data() -> pd.DataFrame:
    D = pd.read_csv(DONDE_SETTINGS["dataset"])
    target_column = DONDE_SETTINGS["target_column"]
    features = [str(f) for f in DONDE_SETTINGS["features"]]
    do_list = DONDE_SETTINGS["do"]

    if target_column not in D.columns:
        raise ValueError(f"目标列 {target_column} 不存在于数据集中")

    if len(do_list) != len(features):
        raise ValueError(f"do 长度({len(do_list)})与 features 长度({len(features)})不一致")

    for d in do_list:
        if str(d).lower() != "do-co":
            raise ValueError(f"本脚本只支持 do-co 算子，配置中出现了: {d}")

    for f in features:
        if f not in D.columns:
            raise ValueError(f"特征列 {f} 不存在于数据集中")
        try:
            pd.to_numeric(D[f])
        except (ValueError, TypeError):
            raise ValueError(
                f"特征列 {f} 无法转换为数值；本脚本只支持 do-co 连续数值特征，"
                f"请勿在 features 中包含离散/类别列"
            )

    return D


# 预处理：目标列二值化 + 按目标类范围裁剪 + min-max 归一化
# 返回 (归一化后的 DataFrame, norm_stats)；norm_stats 是本次归一化实际使用的参数，
# 由调用方与结果一同落盘（保证归一化参数和本次数据集/配置严格配对）
def preprocessing(D: pd.DataFrame):
    df = D.copy()
    target_value = [str(v) for v in DONDE_SETTINGS["target_value"]]
    features = [str(f) for f in DONDE_SETTINGS["features"]]
    target_column = DONDE_SETTINGS["target_column"]

    for f in features:
        df[f] = pd.to_numeric(df[f], errors="coerce")

    df[target_column] = df[target_column].astype(str).isin(target_value).astype(int)
    df_MTS = df[df[target_column] == 1].reset_index(drop=True)

    if len(df_MTS) == 0:
        print("警告: 没有找到目标样本！")
        return df, {}

    # 用目标类在该特征上的范围裁剪全体数据
    stats = {f: {"min": df_MTS[f].min(), "max": df_MTS[f].max()} for f in features}

    # 归一化（min-max），并记录每个特征实际使用的 min/max 供反归一化使用
    norm_stats = {}
    for f in features:
        mi, ma = stats[f]["min"], stats[f]["max"]
        df = df[(df[f] >= mi) & (df[f] <= ma)]
        if len(df) > 0:
            df, stat = normalize(df, [f])
            norm_stats.update(stat)

    print(f"原始数据集大小: {len(D)}")
    print(f"目标样本数量: {len(df_MTS)}")
    print(f"预处理后数据集大小: {len(df)}")
    return df.reset_index(drop=True), norm_stats


# 指标函数（仅连续区间规则）
def calculate_metrics(D: pd.DataFrame, S: Dict) -> Dict:
    target_column = DONDE_SETTINGS["target_column"]
    df = D.copy()
    mask = np.ones(len(df), dtype=bool)

    for feat, SS_val in S.items():
        if not isinstance(SS_val, (list, tuple)) or len(SS_val) != 2:
            continue
        min_val, max_val = float(SS_val[0]), float(SS_val[1])
        col = pd.to_numeric(df[feat], errors="coerce")
        mask &= (col >= min_val) & (col <= max_val)

    y = pd.to_numeric(df[target_column], errors="coerce").fillna(0).values
    total_P = int(np.sum(y))
    total_N = int(len(y) - total_P)
    valid_count = int(np.sum(mask))
    P = int(np.sum(y[mask])) if valid_count > 0 else 0
    N = int(valid_count - P) if valid_count > 0 else 0

    r1 = P / (P + N) if (P + N) > 0 else 0.0
    r2 = P / total_P if total_P > 0 else 0.0
    r3 = r1 * r2

    a, b = 1 + P, 1 + N
    if (a + b) == 0:
        lpv = 0.0
    else:
        lpv = a / (a + b) - 1.65 * np.sqrt((a * b) / ((a + b) ** 2 * (a + b + 1)))
        lpv = round(lpv, 4)

    return {
        "pos": P, "np": N, "pos_tot": total_P, "np_tot": total_N,
        "r1": round(r1, 4), "r2": round(r2, 4), "r3": round(r3, 4), "lpv": lpv,
        "valid_samples": valid_count
    }


# 获取 obs：遍历分区数，找满足 r1/r2 阈值的最优区间（按 lpv 排序）
def find_obs(D: pd.DataFrame) -> Dict:
    need_obs_feat = [str(f) for f in DONDE_SETTINGS["features"]]
    target_column = DONDE_SETTINGS["target_column"]
    nobs_partition_method = DONDE_SETTINGS["nobs_partition_method"]
    nobs_num_partitions = [max(int(v), 2) for v in DONDE_SETTINGS.get("nobs_num_partitions", [2, 4, 6, 8])]
    nobs_r1_thre = DONDE_SETTINGS["nobs_r1_thre"]
    nobs_r2_thre = [min(1.0, max(0.0, v)) for v in DONDE_SETTINGS["nobs_r2_thre"]]

    df = D.copy()
    min_r1_th = min(nobs_r1_thre)
    min_r2_th = min(nobs_r2_thre)

    feat_info = {}
    for feat in need_obs_feat:
        non_nan_mask = df[feat].notna() & df[target_column].notna()
        feat_vals = df.loc[non_nan_mask, feat].values
        if len(feat_vals) == 0:
            min_val, max_val = 0.0, 1.0
        else:
            min_val = np.min(feat_vals)
            max_val = np.max(feat_vals)
        feat_info[feat] = {"min_val": min_val, "max_val": max_val, "feat_vals": feat_vals}

    for n in nobs_num_partitions:
        print(f"\n尝试分区数: {n}")

        continuous_partitions = {}
        for feat in need_obs_feat:
            info = feat_info[feat]
            min_val = info["min_val"]
            max_val = info["max_val"]
            feat_vals = info["feat_vals"]

            if nobs_partition_method == "equal":
                bounds = np.linspace(min_val, max_val, n + 1).tolist()
            elif nobs_partition_method == "proportional":
                sorted_v = np.sort(feat_vals)
                qs = np.linspace(0, 1, n + 1)
                bounds = np.quantile(sorted_v, qs).tolist()
                bounds[0] = min_val
                bounds[-1] = max_val
            else:
                raise ValueError(f"不支持的分区方式: {nobs_partition_method}")

            parts = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
            continuous_partitions[feat] = parts

        feat_parts = [continuous_partitions[f] for f in need_obs_feat]
        all_combos = list(product(*feat_parts))
        print(f"  当前分区组合数: {len(all_combos)}")

        valid_SSs = []
        for combo in all_combos:
            S = {feat: (low, high) for feat, (low, high) in zip(need_obs_feat, combo)}
            metrics = calculate_metrics(df, S)
            if metrics["r1"] >= min_r1_th and metrics["r2"] >= min_r2_th:
                valid_SSs.append({"SS": S, "metrics": metrics})

        print(f"  当前分区满足条件的有效规则数: {len(valid_SSs)}")

        if valid_SSs:
            valid_SSs.sort(key=lambda x: x["metrics"]["lpv"], reverse=True)
            best = valid_SSs[0]
            print(f"\n找到符合条件的规则，分区数: {n}")
            print(f"满足条件的有效规则数: {len(valid_SSs)}")
            print(f"最优 OBS: {best['SS']}")
            print(f"r1={best['metrics']['r1']:.4f}, r2={best['metrics']['r2']:.4f}, lpv={best['metrics']['lpv']:.4f}")
            return {"best_SS": best["SS"], "best_metrics": best["metrics"], "valid_SSs": valid_SSs}

    raise ValueError("无满足阈值的 obs")


# 连续区间分区
def partition(
    feat_values: Union[pd.Series, list, np.ndarray],
    partition_method: str = "equal",
    num_partitions: int = None,
    obs: Tuple[float, float] = None,
    feat_level: int = None
) -> List[list]:
    arr = np.asarray(feat_values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return [[0.0, 1.0]]

    min_val = np.min(arr)
    max_val = np.max(arr)

    if obs is not None:
        obs_l, obs_r = obs

        if partition_method == "equal":
            # 按 obs 两侧范围比例分配分区数
            left_range = obs_l - min_val
            right_range = max_val - obs_r
            total_range_outside_obs = left_range + right_range
            left_ratio = left_range / total_range_outside_obs
            right_ratio = right_range / total_range_outside_obs
            left_count = max(1, int(num_partitions * left_ratio))
            right_count = max(1, int(num_partitions * right_ratio))

            left_bounds = np.linspace(min_val, obs_l, left_count + 1).tolist()
            right_bounds = np.linspace(obs_r, max_val, right_count + 1).tolist()
            bounds = left_bounds[:-1] + right_bounds
        elif partition_method == "proportional":
            # 按 obs 两侧样本点个数比例分配分区数
            valid_left = arr[(arr >= min_val) & (arr <= obs_l)]
            valid_right = arr[(arr >= obs_r) & (arr <= max_val)]
            total_samples_outside_obs = len(valid_left) + len(valid_right)

            if feat_level is None:
                left_ratio = len(valid_left) / total_samples_outside_obs
                right_ratio = len(valid_right) / total_samples_outside_obs
                left_count = max(1, int(num_partitions * left_ratio))
                right_count = max(1, int(num_partitions * right_ratio))
            else:
                left_count = max(1, int(np.ceil((1 / DONDE_SETTINGS["num_partitions_coef"]) * (len(valid_left) ** (1.0 / feat_level)))))
                right_count = max(1, int(np.ceil((1 / DONDE_SETTINGS["num_partitions_coef"]) * (len(valid_right) ** (1.0 / feat_level)))))

            left_qs = np.linspace(0, 1, left_count + 1)
            if len(valid_left) > 0:
                left_bounds = list(np.quantile(np.sort(valid_left), left_qs))
                left_bounds[0] = min_val
                left_bounds[-1] = obs_l
            else:
                left_bounds = [min_val, obs_l]

            right_qs = np.linspace(0, 1, right_count + 1)
            if len(valid_right) > 0:
                right_bounds = list(np.quantile(np.sort(valid_right), right_qs))
                right_bounds[0] = obs_r
                right_bounds[-1] = max_val
            else:
                right_bounds = [obs_r, max_val]

            bounds = left_bounds[:-1] + right_bounds
        else:
            raise ValueError(f"不支持的分区方式: {partition_method}")

        bounds = sorted(set(bounds))
        return [[bounds[i], bounds[i + 1]] for i in range(len(bounds) - 1)]

    if partition_method == "equal":
        bounds = np.linspace(min_val, max_val, num_partitions + 1).tolist()
    elif partition_method == "proportional":
        sorted_vals = np.sort(arr)
        qs = np.linspace(0, 1, num_partitions + 1)
        bounds = list(np.quantile(sorted_vals, qs))
        bounds[0] = min_val
        bounds[-1] = max_val
    else:
        raise ValueError(f"不支持的分区方式: {partition_method}")

    return [[bounds[i], bounds[i + 1]] for i in range(len(bounds) - 1)]


# DO：do-co 生成所有可能的连续区间
def Do(
    feature: str,
    sub_spaces_feat: List[List],
    do_method: str,
    obs: Tuple[float, float] = None,
) -> List[Tuple[float, float]]:
    if do_method != "do-co":
        raise ValueError(f"本脚本只支持 do-co 算子，收到: {do_method}")

    done_sub_space = []
    unique_vals = set()
    for p in sub_spaces_feat:
        for v in p:
            unique_vals.add(v)
    unique_vals = sorted(unique_vals)
    max_val = max(unique_vals)
    min_val = min(unique_vals)
    relaxation_epsilon = DONDE_SETTINGS.get("relaxation_epsilon", 0.1)
    interval_dist = max_val - min_val
    ep_min = min_val - interval_dist * relaxation_epsilon
    ep_max = max_val + interval_dist * relaxation_epsilon

    if obs is not None:
        obs_l, obs_r = obs
        bounds_set = {obs_l, obs_r}
        bounds_set.update(unique_vals)
        bounds = sorted(bounds_set)

        left_bounds = [b for b in bounds if b <= obs_l]
        right_bounds = [b for b in bounds if b >= obs_r]

        # 用集合去重，避免 obs 区间与笛卡尔积重复入列
        cartesian_parts = {(s, e) for s, e in product(left_bounds, right_bounds) if s < e}
        cartesian_parts.update({(obs_l, obs_r), (ep_min, ep_max)})
        for part in sorted(cartesian_parts):
            done_sub_space.append(part)
    else:
        cartesian_parts = [(ep_min, ep_max)]
        for v1 in unique_vals:
            for v2 in unique_vals:
                if v1 != v2:
                    cartesian_parts.append((v1, v2))
        done_sub_space.extend(cartesian_parts)

    return done_sub_space


# 过滤数据：do-co 使用边缘分区过滤
def filter_data_by_edge_sub_space(D, SS, obs_SS):
    """
    只保留当前区间 min_val / max_val 所在的两个边缘分区内的样本。
    例如分区 [0,1][1,2][2,3][3,4][4,6]...[9,10]，当前区间 [0,8]，
    则边缘分区为 [0,1] 与 [7,8]。
    """
    if len(SS) == 0:
        return D

    df = D.copy()
    mask = np.ones(len(df), dtype=bool)

    for feat, SS_val in SS.items():
        if not isinstance(SS_val, (list, tuple)) or len(SS_val) != 2:
            continue

        min_val, max_val = float(SS_val[0]), float(SS_val[1])
        obs = obs_SS.get(feat, None) if obs_SS else None

        col = pd.to_numeric(df[feat], errors="coerce")
        col = col[~pd.isna(col)]

        if len(col) == 0:
            col = pd.to_numeric(df[feat], errors="coerce").fillna(0.0)
            mask &= (col >= min_val) & (col <= max_val)
            continue

        num_partitions = int(np.ceil((1 / DONDE_SETTINGS["num_partitions_coef"]) * ((len(df)) ** (1 / len(DONDE_SETTINGS["features"])))))

        arr = col.values
        data_min = np.min(arr)
        data_max = np.max(arr)

        bounds = []
        if obs is not None:
            obs_l, obs_r = obs
            partition_method = DONDE_SETTINGS.get("partitioning", "equal")
            if partition_method == "equal":
                left_range = obs_l - data_min
                right_range = data_max - obs_r
                total_range_outside_obs = left_range + right_range

                if total_range_outside_obs > 0:
                    left_ratio = left_range / total_range_outside_obs
                    right_ratio = right_range / total_range_outside_obs
                    left_count = max(1, int(num_partitions * left_ratio))
                    right_count = max(1, int(num_partitions * right_ratio))

                    left_bounds = np.linspace(data_min, obs_l, left_count + 1).tolist()
                    right_bounds = np.linspace(obs_r, data_max, right_count + 1).tolist()
                    bounds = left_bounds[:-1] + right_bounds
                else:
                    bounds = [data_min, data_max]
            else:
                valid_left = arr[(arr >= data_min) & (arr <= obs_l)]
                valid_right = arr[(arr >= obs_r) & (arr <= data_max)]
                total_samples_outside_obs = len(valid_left) + len(valid_right)

                if total_samples_outside_obs > 0:
                    left_ratio = len(valid_left) / total_samples_outside_obs
                    right_ratio = len(valid_right) / total_samples_outside_obs
                    left_count = max(1, int(num_partitions * left_ratio))
                    right_count = max(1, int(num_partitions * right_ratio))

                    left_qs = np.linspace(0, 1, left_count + 1)
                    if len(valid_left) > 0:
                        left_bounds = list(np.quantile(np.sort(valid_left), left_qs))
                        left_bounds[0] = data_min
                        left_bounds[-1] = obs_l
                    else:
                        left_bounds = [data_min, obs_l]

                    right_qs = np.linspace(0, 1, right_count + 1)
                    if len(valid_right) > 0:
                        right_bounds = list(np.quantile(np.sort(valid_right), right_qs))
                        right_bounds[0] = obs_r
                        right_bounds[-1] = data_max
                    else:
                        right_bounds = [obs_r, data_max]

                    bounds = left_bounds[:-1] + right_bounds
                else:
                    bounds = [data_min, data_max]
        else:
            bounds = np.linspace(data_min, data_max, num_partitions + 1).tolist()

        bounds = sorted(list(set(bounds)))

        edge_part_l = None
        edge_part_r = None
        for i in range(len(bounds) - 1):
            if bounds[i] <= min_val <= bounds[i + 1]:
                edge_part_l = [bounds[i], bounds[i + 1]]
                break
        for i in range(len(bounds) - 1):
            if bounds[i] <= max_val <= bounds[i + 1]:
                edge_part_r = [bounds[i], bounds[i + 1]]
                break

        if edge_part_l is None:
            edge_part_l = [min_val, min_val + (max_val - min_val) / 10 if max_val > min_val else min_val + 1]
        if edge_part_r is None:
            edge_part_r = [max_val - (max_val - min_val) / 10 if max_val > min_val else max_val - 1, max_val]

        col = pd.to_numeric(df[feat], errors="coerce").fillna(0.0)
        mask &= ((col >= edge_part_l[0]) & (col <= edge_part_l[1])) | \
                ((col >= edge_part_r[0]) & (col <= edge_part_r[1]))

    return df[mask].reset_index(drop=True)


# 递归：逐特征 分区 -> DO -> 过滤，得到采样空间
def P_and_D_recursive(
    D,
    obs_SS={},
    feature_idx=0,
    current_SS=None,
    done_sub_space_all=None
):
    feats = DONDE_SETTINGS["features"]

    if current_SS is None:
        current_SS = {}
    if done_sub_space_all is None:
        done_sub_space_all = []
    if feature_idx >= len(feats):
        done_sub_space_all.append(current_SS.copy())
        return done_sub_space_all

    feat_level = len(feats) - feature_idx
    current_feat = feats[feature_idx]
    partition_method = DONDE_SETTINGS["partitioning"]

    # 计算 obs 覆盖的样本点个数
    obs_covered_count = 0
    if obs_SS:
        mask = np.ones(len(D), dtype=bool)
        for feat, obs in obs_SS.items():
            if obs is not None:
                obs_l, obs_r = obs
                mask &= (D[feat] >= obs_l) & (D[feat] <= obs_r)
        obs_covered_count = int(np.sum(mask))

    num_partitions = int(np.ceil((1 / DONDE_SETTINGS["num_partitions_coef"]) * ((len(D) - obs_covered_count) ** (1 / len(feats)))))
    obs = obs_SS.get(current_feat, None)

    # 按已选区间过滤数据
    if current_SS:
        filtered_D = filter_data_by_edge_sub_space(D, current_SS, obs_SS)
        if len(filtered_D) == 0:
            return done_sub_space_all
    else:
        filtered_D = D.copy()

    # 分区 + DO
    sub_spaces = partition(
        feat_values=filtered_D[current_feat],
        partition_method=partition_method,
        num_partitions=num_partitions,
        obs=obs,
        feat_level=feat_level
    )
    done_sub_spaces = Do(
        feature=current_feat,
        sub_spaces_feat=sub_spaces,
        do_method="do-co",
        obs=obs
    )

    # 递归
    for space in done_sub_spaces:
        current_SS[current_feat] = space
        P_and_D_recursive(
            D=D,
            obs_SS=obs_SS,
            feature_idx=feature_idx + 1,
            current_SS=current_SS,
            done_sub_space_all=done_sub_space_all
        )
        del current_SS[current_feat]

    return done_sub_space_all


# 重要性采样
def importance_sampling(SS, D, sample_size=100):
    """
    1. 从 SS 反推每个特征的分区
    2. 计算每个分区的 lpv，softmax 归一化为概率
    3. 计算每条 SS 规则的联合概率并全局归一化
    4. 按概率采样并去重
    """
    if len(SS) == 0:
        return []

    feats = DONDE_SETTINGS["features"]
    sample_size = min(sample_size, len(SS))

    def to_hashable(v):
        if isinstance(v, (list, tuple)):
            return tuple(to_hashable(x) for x in v)
        if isinstance(v, dict):
            return tuple(sorted((k, to_hashable(x)) for k, x in v.items()))
        return v

    # 步骤1：反推每个特征的分区
    feat_partitions = {}
    for feat in feats:
        values = set()
        for ss in SS:
            values.add(to_hashable(ss[feat]))
        feat_partitions[feat] = sorted(values)

    # 步骤2/3：分区 lpv + softmax 概率
    feat_part_prob = {}
    for feat, parts in feat_partitions.items():
        part_scores = []
        for part in parts:
            m = calculate_metrics(D, {feat: part})
            P, N = m["pos"], m["np"]
            a, b = 1 + P, 1 + N
            total = a + b
            if total == 0:
                lpv = 0.0
            else:
                mean = a / total
                std = np.sqrt((a * b) / (total ** 2 * (total + 1)))
                lpv = max(mean - 1.65 * std, 1e-6)
            part_scores.append(lpv)

        scores_np = np.array(part_scores, dtype=np.float32)
        scores_np = scores_np - np.max(scores_np)
        exp_scores = np.exp(scores_np)
        prob = exp_scores / np.sum(exp_scores)
        feat_part_prob[feat] = dict(zip(parts, prob))

    # 步骤4：每条 SS 的联合概率
    ss_scores = []
    for ss in SS:
        log_p = 0.0
        for feat in feats:
            log_p += np.log(feat_part_prob[feat].get(to_hashable(ss[feat]), 1e-6))
        ss_scores.append(np.exp(log_p))

    # 步骤5：全局归一化
    total_score = sum(ss_scores)
    ss_probs = [s / total_score for s in ss_scores] if total_score > 0 else [1 / len(SS)] * len(SS)
    ss_probs = np.array(ss_probs)
    ss_probs = ss_probs / ss_probs.sum()

    # 步骤6：按概率采样 + 去重
    indices = np.random.choice(len(SS), size=sample_size * 2, p=ss_probs, replace=True)
    unique_samples = []
    seen = set()
    for idx in indices:
        sample = SS[idx]
        key = to_hashable(sample)
        if key not in seen:
            seen.add(key)
            unique_samples.append(sample)
        if len(unique_samples) >= sample_size:
            break

    print(f"OK 重要性采样完成：{len(unique_samples)} 条有效规则")
    return unique_samples


# 采样
def sampling(SS: list, D: pd.DataFrame, sampling_method: str = "random"):
    if sampling_method == "random":
        k = min(DONDE_SETTINGS["sample_size"], len(SS))
        sampled_ss = random.sample(SS, k=k)
    elif sampling_method == "exhaustive":
        sampled_ss = SS
    elif sampling_method == "importance":
        sampled_ss = importance_sampling(SS, D, sample_size=DONDE_SETTINGS["sample_size"])
    else:
        raise ValueError(f"不支持的采样方式: {sampling_method}")

    final_tuple = []
    for s in sampled_ss:
        metrics = calculate_metrics(D, s)
        s["metrics"] = metrics
        final_tuple.append((s, metrics))
    return final_tuple


# 按覆盖样本集合去重：不同区间端点可能命中完全相同的样本，保留首次出现者
def dedupe_by_coverage(D: pd.DataFrame, samples: list) -> list:
    if len(samples) <= 1:
        return samples
    tracked = D.copy()
    tracked["__donde_row_id__"] = np.arange(len(D))
    seen = set()
    kept = []
    for item in samples:
        ss = item[0] if isinstance(item, tuple) else item
        sub = calculate_metrics_mask(tracked, ss)
        ids = frozenset(tracked.loc[sub, "__donde_row_id__"].tolist())
        if ids in seen:
            continue
        seen.add(ids)
        kept.append(item)
    return kept


# 返回规则覆盖的布尔掩码（与 calculate_metrics 的过滤语义一致）
def calculate_metrics_mask(D: pd.DataFrame, S: Dict) -> np.ndarray:
    mask = np.ones(len(D), dtype=bool)
    for feat, SS_val in S.items():
        if not isinstance(SS_val, (list, tuple)) or len(SS_val) != 2:
            continue
        col = pd.to_numeric(D[feat], errors="coerce").fillna(0.0)
        mask &= (col >= float(SS_val[0])) & (col <= float(SS_val[1]))
    return mask


# 构建结果表：连续特征 a/b 列 + 指标列
def build_SS_dataframe(Dp: pd.DataFrame, SSs: list):
    feat_names = [str(f) for f in DONDE_SETTINGS["features"]]
    header = []
    for f in feat_names:
        header.append(f"{f}_a")
        header.append(f"{f}_b")

    metrics_cols = ["pos", "np", "pos_tot", "np_tot", "r1", "r2", "r3", "lpv", "valid_samples"]
    header.extend(metrics_cols)

    rows = []
    for SS_item in SSs:
        SS_dict, metrics_dict = SS_item
        row = {}
        for f in feat_names:
            a, b = SS_dict.get(f, (None, None))
            row[f"{f}_a"] = a
            row[f"{f}_b"] = b
        for col in metrics_cols:
            row[col] = metrics_dict.get(col, None)
        rows.append(row)

    df_SS = pd.DataFrame(rows, columns=header)
    return df_SS, header


# 主流程：读取 -> 预处理 -> OBS -> 分区+DO -> 采样 -> 保存
if __name__ == "__main__":
    D = read_data()
    print("特征列表:", [str(f) for f in DONDE_SETTINGS["features"]])

    DP, norm_stats = preprocessing(D)

    output_dir = DONDE_SETTINGS.get("output_dir", "tmp/")
    os.makedirs(output_dir, exist_ok=True)
    # 删除上一次运行遗留的归一化参数，避免与新数据集/新配置混淆
    stats_path = os.path.join(output_dir, NORM_STATS_FILENAME)
    if os.path.exists(stats_path):
        os.remove(stats_path)

    sampling_method = DONDE_SETTINGS.get("sampling", "exhaustive")
    # precise 等价降级为 proportional + exhaustive
    if sampling_method == "precise":
        DONDE_SETTINGS["partitioning"] = "proportional"
        sampling_method = "exhaustive"

    obs_info = find_obs(DP)
    obs_SS = obs_info["best_SS"]

    SS = P_and_D_recursive(DP, obs_SS)
    print(f"\n采样空间规则数量: {len(SS)}")

    final_tuple = sampling(SS, DP, sampling_method=sampling_method)
    print(f"采样后规则数量: {len(final_tuple)}")

    before = len(final_tuple)
    final_tuple = dedupe_by_coverage(DP, final_tuple)
    if len(final_tuple) != before:
        print(f"覆盖去重后规则数量: {len(final_tuple)}（移除 {before - len(final_tuple)} 条覆盖完全相同的规则）")

    df_SS, header = build_SS_dataframe(DP, final_tuple)
    sampling_path = os.path.join(output_dir, "donde_sampling.csv")
    df_SS.to_csv(sampling_path, index=False)
    print(f"OK 采样结果已保存至 {sampling_path}")

    obs_SS_df, _ = build_SS_dataframe(DP, [(obs_SS, obs_info["best_metrics"])])
    base_path = os.path.join(output_dir, "donde_base.csv")
    obs_SS_df.to_csv(base_path, index=False)
    print(f"OK obs结果已保存至 {base_path}")

    # 归一化参数与采样结果在同一次成功运行里一起落盘，并记录数据集身份，供反归一化配对校验
    meta = build_meta(
        DONDE_SETTINGS["dataset"], DONDE_SETTINGS["target_column"],
        DONDE_SETTINGS["target_value"], [str(f) for f in DONDE_SETTINGS["features"]],
    )
    save_stats(norm_stats, stats_path, meta=meta)
    print(f"OK 归一化参数已保存至 {stats_path}")
