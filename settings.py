"""
do_co_only.py 专用配置（只支持 do-co 连续区间算子）。

用法：只改下面的 USER_CONFIG 字典，填 4 个值即可。最后一行自动补全 do 并构建配置。

必填 4 项：
    dataset / target_column / target_value / features
do 自动补成 do-co，无需填写；其余参数走默认值。
需要调参时（如 sampling / num_partitions_coef）在字典里加一行即可。

算子/分区/采样说明、配置校验与构建函数见同目录的 settings_help.py。


    #"sampling": "precise",              # precise / exhaustive / random / importance
    # 可选调参（不写走默认值）：
    # "num_partitions_coef": 1,
    # "nobs_r1_thre": [1.0],
    # "nobs_r2_thre": [0.05],

"""

from settings_helper import _DATASET_DIR, build_config


# ======================================================================
# 用户配置：填 4 个值即可
# ======================================================================
_USER_CONFIG = {
    "dataset": _DATASET_DIR / "vehicle_silhouettes.csv",
    "target_column": "class",
    "target_value": ["bus"],              
    "features": ["compactness", "radius_ratio",
                 "max_length_aspect_ratio", "hollows_ratio"],
    # available features: compactness,circularity,distance_circularity,radius_ratio,pr_axis_aspect_ratio,max_length_aspect_ratio,scatter_ratio,elongatedness,pr_axis_rectangularity
    # available  target values: opel, saab, bus, van
}

_USER_CONFIG = {
    "dataset": _DATASET_DIR / "breast_cancer_wisconsin.csv",
    "target_column": "target",
    "target_value": [1],              
    "features": ["mean radius","mean texture","mean perimeter"],
    # available features: mean radius,mean texture,mean perimeter,mean area,mean smoothness,mean compactness,mean concavity,mean concave points,mean symmetry,mean fractal dimension,radius error,texture error,perimeter error,area error,smoothness error,compactness error,concavity error,concave points error,symmetry error,fractal dimension error,worst radius,worst texture,worst perimeter,worst area,worst smoothness,worst compactness
    # available  target values: 0, 1
}

_USER_CONFIG = {
    "dataset": _DATASET_DIR / "rice_cammeo_osmancik.csv",
    "target_column": "Class",
    "target_value": ["Cammeo"],              
    "features": ["Perimeter"],
    # available features: Perimeter,Major_Axis_Length,Minor_Axis_Length,Eccentricity,Convex_Area
    # available  target values: Cammeo, Osmancik
}

USER_CONFIG = {
    "dataset": _DATASET_DIR / "rice_cammeo_osmancik.csv",
    "target_column": "Class",
    "target_value": ["Osmancik"],
    "features": ["Area", "Eccentricity"],
    # available features: Area,Perimeter,Major_Axis_Length,Minor_Axis_Length,Eccentricity,Convex_Area,Extent
    # available target values: Cammeo,Osmancik
}

donde_settings = build_config(**USER_CONFIG)
