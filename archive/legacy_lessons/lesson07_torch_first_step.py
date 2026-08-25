"""
第七课: PyTorch 的第一步

这份文件只做一件事:
把“一个模型是怎么从输入算到 loss，再更新参数”的过程写得非常直白。

这次先不用 class，不用 self。
我们只看最小流程:
X -> Linear -> Sigmoid -> Loss -> Backward -> Step
"""

import torch
import torch.nn as nn
import torch.optim as optim


def make_fake_data():
    """
    造一小份二分类数据。

    X: 6 条样本，每条 2 个特征
    y: 6 个标签，0 或 1
    """
    X = torch.tensor(
        [
            [0.1, 1.2],
            [1.0, 1.8],
            [1.1, 1.0],
            [2.0, 1.0],
            [2.2, 2.5],
            [3.0, 2.7],
        ],
        dtype=torch.float32,
    )
    y = torch.tensor([[0.0], [0.0], [0.0], [1.0], [1.0], [1.0]])
    return X, y


def explain_tensor():
    """
    先看 Tensor 长什么样。
    """
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([[1, 2], [3, 4]])

    print("a =", a)
    print("a.shape =", a.shape)
    print("b =\n", b)
    print("b.shape =", b.shape)


def explain_linear_layer(X):
    """
    Linear 层的作用:
    输入 2 个特征，输出 1 个数。

    这一步还不是“分类结果”。
    它只是先做一个线性变换。
    """
    linear = nn.Linear(2, 1)
    out = linear(X)
    return linear, out


def explain_sigmoid(z):
    """
    sigmoid 把数字压到 0~1 之间。
    """
    return torch.sigmoid(z)


def explain_loss(pred, y):
    """
    二分类里，loss 常常表示预测和真实答案差得有多远。
    """
    criterion = nn.BCELoss()
    loss = criterion(pred, y)
    return criterion, loss


def one_training_step(X, y):
    """
    做一次完整训练:
    1. 创建线性层
    2. 前向传播
    3. 算 loss
    4. 反向传播
    5. 更新参数
    """
    linear = nn.Linear(2, 1)
    optimizer = optim.SGD(linear.parameters(), lr=0.1)

    logits = linear(X)
    pred = torch.sigmoid(logits)
    criterion = nn.BCELoss()
    loss = criterion(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return linear, pred, loss


def main():
    X, y = make_fake_data()
    print("X.shape =", X.shape)
    print("y.shape =", y.shape)

    print("\n--- Tensor 示例 ---")
    explain_tensor()

    print("\n--- Linear 层示例 ---")
    linear, raw_out = explain_linear_layer(X)
    print("raw_out.shape =", raw_out.shape)
    print("raw_out =\n", raw_out)

    print("\n--- Sigmoid 之后 ---")
    probs = explain_sigmoid(raw_out)
    print("probs =\n", probs)

    print("\n--- Loss ---")
    criterion, loss = explain_loss(probs, y)
    print("loss =", loss.item())

    print("\n--- 一次训练更新 ---")
    trained_linear, pred, new_loss = one_training_step(X, y)
    print("pred =\n", pred)
    print("new_loss =", new_loss.item())


if __name__ == "__main__":
    main()
