"""任务配置。

这里放不同任务最常见的参数模板。
"""

# 二分类
binary_classification = {
    "name": "binary",
    "loss": "bce",
    "output_dim": 1,
    "threshold": 0.5,
}

# 多分类
multiclass_classification = {
    "name": "multiclass",
    "loss": "cross_entropy",
    "output_dim": 10,
}

# 回归
regression = {
    "name": "regression",
    "loss": "mse",
    "output_dim": 1,
}

