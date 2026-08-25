"""实验配置。

这里放训练相关的常用参数模板。
"""

# 最小二分类演示
toy_binary_demo = {
    "data": "toy_binary",
    "batch_size": 2,
    "shuffle": True,
    "epochs": 10,
    "lr": 0.01,
    "optimizer": "adam",
}

