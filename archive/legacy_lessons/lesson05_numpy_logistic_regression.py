"""
第五课: 用 NumPy 理解“训练”是怎么回事

这一课先不靠 PyTorch，直接用 NumPy 看懂最核心的深度学习流程:
1. 输入数据
2. 前向传播
3. 计算 loss
4. 参数更新

这其实就是神经网络训练的原型。
"""

import numpy as np


def sigmoid(z):
    """
    练习 1:
    实现 sigmoid 函数。

    会用到的函数/公式:
    - `np.exp(x)`: 指数函数
    - sigmoid(z) = 1 / (1 + exp(-z))
    """
    # TODO
    out = None
    return out


def predict_proba(X, w, b):
    """
    练习 2:
    计算线性输出并经过 sigmoid。

    公式:
    z = X @ w + b
    y_hat = sigmoid(z)

    会用到的函数/运算:
    - `@`: 矩阵乘法
    - `+ b`: 广播加法
    """
    # TODO
    z = None
    y_hat = None
    return y_hat


def binary_cross_entropy(y_true, y_pred):
    """
    练习 3:
    计算二分类交叉熵 loss。

    公式:
    -mean(y * log(p) + (1-y) * log(1-p))

    会用到的函数:
    - `np.log(x)`: 对数
    - `np.mean(x)`: 平均值
    """
    # TODO
    eps = 1e-7
    loss = None
    return loss


def make_fake_data():
    """
    造一点很小的二维分类数据。

    我们把它想成两个特征:
    - feature_1
    - feature_2

    标签只有 0/1。
    """
    X = np.array(
        [
            [0.1, 1.2],
            [1.0, 1.8],
            [1.1, 1.0],
            [2.0, 1.0],
            [2.2, 2.5],
            [3.0, 2.7],
        ]
    )
    y = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    return X, y


def init_params(n_features):
    """
    练习 4:
    初始化参数 w 和 b。

    会用到的函数:
    - `np.zeros(n)`: 创建全 0 向量
    """
    # TODO
    w = None
    b = None
    return w, b


def train_one_step(X, y, w, b, lr):
    """
    练习 5:
    做一步最简单的梯度下降更新。

    这里我们把梯度也直接写出来，让你先看到训练过程长什么样。
    """
    # TODO
    y_pred = None
    dw = None
    db = None

    w_new = None
    b_new = None
    loss = None
    return w_new, b_new, loss


def train(X, y, steps=20, lr=0.1):
    """
    练习 6:
    训练若干步，观察 loss 是否下降。
    """
    # TODO
    w, b = None, None
    history = []
    return w, b, history


def main():
    X, y = make_fake_data()
    print("X.shape =", X.shape)
    print("y.shape =", y.shape)

    w, b = init_params(X.shape[1])
    print("init w =", w)
    print("init b =", b)

    y_hat = predict_proba(X, w, b)
    print("initial pred =", y_hat)
    print("initial loss =", binary_cross_entropy(y, y_hat))

    w, b, history = train(X, y, steps=10, lr=0.5)
    print("trained w =", w)
    print("trained b =", b)
    print("loss history =", history)


if __name__ == "__main__":
    main()
