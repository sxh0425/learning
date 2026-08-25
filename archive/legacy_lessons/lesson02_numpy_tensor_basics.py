"""
第二课: NumPy 里的“张量思维”

这一课不追求把 NumPy 学全，只学深度学习里最常用的几个动作:
1. 取子数组
2. 看 batch 维度
3. 变形 reshape
4. 拼接数据
5. 做最小的预处理

你写代码时先不用怕“写得不优雅”，先把逻辑跑通就行。
"""

import numpy as np


def build_fake_eeg():
    """
    造一点假数据，帮助理解维度。

    我们假设:
    - 3 个样本
    - 每个样本 4 个通道
    - 每个通道只有 5 个时间点

    所以数据形状应该是 (3, 4, 5)
    """
    data = np.array(
        [
            [
                [1, 2, 3, 4, 5],
                [6, 7, 8, 9, 10],
                [11, 12, 13, 14, 15],
                [16, 17, 18, 19, 20],
            ],
            [
                [21, 22, 23, 24, 25],
                [26, 27, 28, 29, 30],
                [31, 32, 33, 34, 35],
                [36, 37, 38, 39, 40],
            ],
            [
                [41, 42, 43, 44, 45],
                [46, 47, 48, 49, 50],
                [51, 52, 53, 54, 55],
                [56, 57, 58, 59, 60],
            ],
        ]
    )
    return data


def take_first_sample(x):
    """
    练习 1:
    取出第 1 个样本。

    如果 x 的形状是 (3, 4, 5)，
    那么第 1 个样本的形状应该是 (4, 5)
    """
    # TODO
    out = x[0]
    return out


def take_first_channel_of_first_sample(x):
    """
    练习 2:
    取出第 1 个样本的第 1 个通道。

    结果形状应该是 (5,)
    """
    # TODO
    out = x[0,0]
    return out


def flatten_sample(x):
    """
    练习 3:
    把一个样本从 (4, 5) 拉平成 (20,)

    这在简单机器学习里很常见。
    深度学习里不一定总这么做，但理解它很重要。
    """
    # TODO
    out = x.reshape(-1)
    return out


def add_sample_dimension(x):
    """
    练习 4:
    给一维向量加一个 batch 维度。

    例如:
    [1, 2, 3] -> (1, 3)

    这在模型推理时很常见:
    明明只有一条样本，也要伪装成 batch=1。

    会用到的函数:
    - `reshape(...)`: 改变形状
    - `reshape(1, -1)`: 变成 1 行多列
    """
    # TODO
    out = x.reshape(1, -1)
    return out


def stack_two_batches(a, b):
    """
    练习 5:
    把两个样本堆成一个 batch。

    输入:
    a.shape = (4, 5)
    b.shape = (4, 5)

    输出:
    (2, 4, 5)

    会用到的函数:
    - `np.stack([...], axis=0)`: 沿着新维度堆叠
    """
    # TODO
    out = np.stack([a,b],axis=0)
    return out


def standardize(x):
    """
    练习 6:
    标准化:
    (x - mean) / std

    这是机器学习/深度学习里很常见的预处理。

    会用到的函数:
    - `x.mean()`: 平均值
    - `x.std()`: 标准差
    """
    # TODO
    out = ( x - x.mean()) / x.std()
    return out


def main():
    x = build_fake_eeg()
    print("x.shape =", x.shape)
    print("x =\n", x)

    print("\n第一个样本:")
    s1 = take_first_sample(x)
    print(s1)
    print("s1.shape =", s1.shape)

    print("\n第一个样本的第一个通道:")
    c1 = take_first_channel_of_first_sample(x)
    print(c1)
    print("c1.shape =", c1.shape)

    print("\n拉平样本:")
    flat = flatten_sample(s1)
    print(flat)
    print("flat.shape =", flat.shape)

    print("\n加 batch 维度:")
    batched = add_sample_dimension(flat)
    print(batched)
    print("batched.shape =", batched.shape)

    print("\n堆叠两个样本:")
    batch2 = stack_two_batches(s1, s1)
    print("batch2.shape =", batch2.shape)

    print("\n标准化:")
    raw = np.array([10.0, 20.0, 30.0, 40.0])
    print(standardize(raw))


if __name__ == "__main__":
    main()
