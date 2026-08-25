"""
第 9 课: 用 DataLoader 训练模型

这一课把前面两件事接起来:
1. 第 6 课学过的训练流程
2. 第 8 课学过的 DataLoader 和 batch

你要理解的主线:
不是一次把全部 X 喂给模型，而是每次喂一个 batch。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def make_fake_data():
    """
    构造二分类数据。

    复习:
    - X.shape = (6, 2)
    - y.shape = (6,)
    - 训练时为了配合 BCELoss，y_batch 后面要变成 (batch_size, 1)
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


def build_loader(X, y, batch_size=2):
    """
    练习 1:
    把 X、y 变成 DataLoader。

    会用到:
    - TensorDataset(X, y)
    - DataLoader(dataset, batch_size=batch_size, shuffle=True)

    为什么 `shuffle=True`:
    - 训练时通常要打乱样本顺序
    - 这样模型不容易记住原始排列
    - 训练会更稳一些
    """
    # TODO
    dataset = TensorDataset(X,y)
    loader = DataLoader(dataset, batch_size = batch_size, shuffle = True)
    return loader


def build_model():
    """
    练习 2:
    创建一个最简单的二分类模型。

    这次我们改成 `class` 版本，因为你后面会经常见到这种写法。

    会用到:
    - `class`
    - `nn.Module`
    - `self.linear = nn.Linear(2, 1)`
    - `self.sigmoid = nn.Sigmoid()`
    """
    class SimpleBinaryClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            # TODO: 定义线性层
            self.linear = nn.Linear(2,1)
            # TODO: 定义 sigmoid
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            # TODO: 先线性变换，再 sigmoid
            out = self.linear(x)
            out = self.sigmoid(out)
            return out

    # TODO: 返回模型对象
    model = SimpleBinaryClassifier()
    return model


def train_one_epoch(model, loader, criterion, optimizer):
    """
    练习 3:
    用一个 epoch 遍历所有 batch。

    标准流程:
    1. model.train()
    2. for X_batch, y_batch in loader:
    3. pred = model(X_batch)
    4. y_batch = y_batch.reshape(-1, 1)
    5. loss = criterion(pred, y_batch)
    6. 清空梯度、反向传播、更新参数

    这一题比上一课稍难，但它就是正式训练的样子。
    """
    # TODO
    model.train()
    total_loss = 0.0
    for x_batch, y_batch in loader:
        pred = model(x_batch)
        loss = criterion(pred, y_batch.reshape(-1, 1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss


def train(model, loader, epochs=10, lr=0.1):
    """
    练习 4:
    训练多个 epoch，并记录每个 epoch 的平均 loss。

    会用到:
    - build loss: nn.BCELoss()
    - build optimizer: optim.SGD(model.parameters(), lr=lr)
    - history.append(...)
    """
    # TODO
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr = lr)
    history = []
    for _ in range(epochs):
        loss = train_one_epoch(model, loader, criterion=criterion, optimizer=optimizer)
        history.append(loss)
    return history


def predict(model, X):
    """
    练习 5:
    推理。

    会用到:
    - model.eval()
    - torch.no_grad()
    """
    # TODO
    model.eval()
    with torch.no_grad():
        pred = model(X)
    return pred


def main():
    X, y = make_fake_data()
    loader = build_loader(X, y, batch_size=2)
    model = build_model()

    print("训练前预测:")
    print(predict(model, X).squeeze())

    history = train(model, loader, epochs=10, lr=0.1)
    print("loss history =", history)

    print("训练后预测:")
    print(predict(model, X).squeeze())


if __name__ == "__main__":
    main()
