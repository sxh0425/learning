"""
第 11 课: MLP 和隐藏层

这一课开始学习真正更像“神经网络”的结构。

前面我们的模型是:
输入 -> Linear -> Sigmoid

这一课变成:
输入 -> Linear -> ReLU -> Linear -> Sigmoid

多出来的东西:
1. hidden layer: 隐藏层
2. ReLU: 激活函数

你要先理解:
隐藏层不是输出结果，它是模型中间学出来的一种表示。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def make_fake_data():
    """
    构造二分类数据。

    复习:
    - X.shape = (8, 2)
    - y.shape = (8,)
    - 每条样本有 2 个特征
    """
    X = torch.tensor(
        [
            [0.1, 1.2],
            [1.0, 1.8],
            [1.1, 1.0],
            [1.5, 1.3],
            [2.0, 1.0],
            [2.2, 2.5],
            [3.0, 2.7],
            [3.2, 2.0],
        ],
        dtype=torch.float32,
    )
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.float32)
    return X, y


def build_loader(X, y, batch_size=2):
    """
    练习 1:
    构造 DataLoader。

    复习:
    - TensorDataset(X, y)
    - DataLoader(dataset, batch_size=batch_size, shuffle=True)
    """
    # TODO
    dataset = TensorDataset(X,y)
    loader = DataLoader(dataset, batch_size,shuffle = True)
    return loader


class MLPBinaryClassifier(nn.Module):
    """
    练习 2:
    定义一个带隐藏层的二分类模型。

    模型结构:
    - fc1: Linear(2, 4)
    - relu: ReLU()
    - fc2: Linear(4, 1)
    - sigmoid: Sigmoid()

    为什么 Linear(2, 4):
    - 输入有 2 个特征
    - 隐藏层先变成 4 个中间特征

    为什么 Linear(4, 1):
    - 隐藏层有 4 个中间特征
    - 二分类最后输出 1 个概率
    """

    def __init__(self):
        super().__init__()
        # TODO: 定义 fc1
        self.fc1 = nn.Linear(2,4)
        # TODO: 定义 ReLU
        self.relu = nn.ReLU()
        # TODO: 定义 fc2
        self.fc2 = nn.Linear(4,1)
        # TODO: 定义 sigmoid
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        练习 3:
        写前向传播。

        顺序:
        x -> fc1 -> relu -> fc2 -> sigmoid
        """
        # TODO
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return out


def train_one_epoch(model, loader, criterion, optimizer):
    """
    练习 4:
    训练一个 epoch。

    复习:
    - model.train()
    - for X_batch, y_batch in loader
    - pred = model(X_batch)
    - y_batch.reshape(-1, 1)
    - zero_grad / backward / step
    """
    # TODO
    total_loss = 0.0
    model.train()
    for x_batch, y_batch in loader:
        pred = model(x_batch)
        loss = criterion(pred, y_batch.reshape(-1, 1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss


def train(model, loader, epochs=20, lr=0.1):
    """
    练习 5:
    多轮训练。

    复习:
    - nn.BCELoss()
    - optim.SGD(model.parameters(), lr=lr)
    """
    # TODO
    history = []
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(),lr)
    for _ in range(epochs):
        loss = train_one_epoch(model, loader, criterion, optimizer)
        history.append(loss)
    return history


def predict(model, X):
    """
    练习 6:
    推理。

    指标先不展开，这里只看模型输出的概率。

    会用到:
    - model.eval()
    - with torch.no_grad():
    """
    # TODO
    model.eval()
    with torch.no_grad():
        pred = model(X)
    return pred


def main():
    X, y = make_fake_data()
    loader = build_loader(X, y, batch_size=2)
    model = MLPBinaryClassifier()

    print("训练前预测:")
    print(predict(model, X).reshape(-1))

    history = train(model, loader, epochs=20, lr=0.1)
    print("loss history =", history)

    print("训练后预测:")
    print(predict(model, X).reshape(-1))


if __name__ == "__main__":
    main()
