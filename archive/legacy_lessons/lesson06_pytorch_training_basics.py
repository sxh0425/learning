"""
第六课: PyTorch 训练入门

这课开始进入真正的深度学习主线。

你要先学会这条链路:
1. Tensor
2. Model
3. Loss
4. Optimizer
5. Train loop

这份文件是教学版，不追求工业风，只追求你看得懂、能练手。
"""

import torch
import torch.nn as nn
import torch.optim as optim


def make_fake_data():
    """
    造一组二分类数据。

    X: (样本数, 特征数)
    y: (样本数,)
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
    y = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.float32)
    return X, y


class SimpleBinaryClassifier(nn.Module): #继承了torch的nn.Module
    """
    一个最小的二分类模型:
    Linear -> Sigmoid

    你可以先把它理解成:
    - 先做线性变换
    - 再把结果压到 0~1
    """

    def __init__(self, in_features): #模型的初始化部分
        super().__init__()
        self.linear = nn.Linear(in_features, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # TODO: 线性层 + sigmoid
        out = self.linear(x)
        out = self.sigmoid(out)
        return out


def build_model():
    """
    练习 1:
    创建模型。

    会用到的函数/类:
    - `SimpleBinaryClassifier(in_features)`
    """
    # TODO
    model = SimpleBinaryClassifier(in_features = 2)
    return model


def build_loss():
    """
    练习 2:
    创建 loss 函数。

    二分类最常见的入门选择:
    - `nn.BCELoss()`
    """
    # TODO
    criterion = nn.BCELoss()
    return criterion


def build_optimizer(model, lr):
    """
    练习 3:
    创建优化器。

    会用到的函数/类:
    - `optim.SGD(model.parameters(), lr=...)`
    """
    # TODO
    optimizer = optim.SGD(model.parameters(),lr = lr)
    return optimizer


def train_one_epoch(model, X, y, criterion, optimizer):
    """
    练习 4:
    训练 1 个 epoch。

    标准步骤:
    1. model.train()
    2. 前向传播
    3. 算 loss
    4. optimizer.zero_grad()
    5. loss.backward()
    6. optimizer.step()
    """
    # TODO
    model.train()
    pred = model(X)
    loss = criterion(pred, y.reshape(-1, 1))
    optimizer.zero_grad() #把上一次的梯度清空
    loss.backward() #反向传播
    optimizer.step()
    return loss.item(), pred #这个item是从张量变成数字


def train(model, X, y, steps=20, lr=0.1):
    """
    练习 5:
    完整训练循环。
    """
    # TODO
    criterion = build_loss()
    optimizer = build_optimizer(model,lr)
    history = []

    for _ in range(steps):
        loss,pred = train_one_epoch(model,X,y,criterion = criterion,optimizer = optimizer)
        history.append(loss)

    return history


def predict(model, X):
    """
    练习 6:
    推理阶段。

    会用到的函数:
    - `model.eval()`
    - `torch.no_grad()`
    """
    # TODO
    model.eval()
    with torch.no_grad():
        pred = model(X)
    return pred


def main():
    X, y = make_fake_data()
    model = build_model()

    print("X.shape =", X.shape)
    print("y.shape =", y.shape)
    print("before training =", predict(model, X).squeeze())

    history = train(model, X, y, steps=30, lr=0.1)
    print("loss history =", history)
    print("after training =", predict(model, X).squeeze())


if __name__ == "__main__":
    main()
