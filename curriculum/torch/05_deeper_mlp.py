"""
第 12 课: 更深一点的 MLP

这一课继续练模型结构。

你前面已经学过:
1. 单层二分类模型
2. 带隐藏层的 MLP
3. DataLoader 和训练循环

这一课的目标:
1. 看懂更深的 MLP
2. 继续熟练 Linear / ReLU / Sigmoid
3. 练习自己写一个稍微深一点的模型

先不要把它想得很复杂，本质还是:
输入 -> 若干层 Linear + ReLU -> 输出层
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def make_fake_data():
    """
    构造二分类数据。

    复习:
    - X.shape = (10, 2)
    - y.shape = (10,)
    - 这里还是一个很小的假数据集
    """
    X = torch.tensor(
        [
            [0.1, 1.2],
            [1.0, 1.8],
            [1.1, 1.0],
            [1.5, 1.3],
            [1.6, 1.9],
            [2.0, 1.0],
            [2.2, 2.5],
            [2.8, 2.1],
            [3.0, 2.7],
            [3.2, 2.0],
        ],
        dtype=torch.float32,
    )
    y = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.float32)
    return X, y


def build_loader(X, y, batch_size=2, shuffle=True):
    """
    练习 1:
    构造 DataLoader。

    复习:
    - TensorDataset(X, y)
    - DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    """
    # TODO
    dataset = TensorDataset(X,y)
    loader = DataLoader(dataset, batch_size, shuffle = shuffle)
    return loader


class DeepMLPBinaryClassifier(nn.Module):
    """
    练习 2:
    定义一个更深一点的二分类模型。

    模型结构:
    - fc1: Linear(2, 8)
    - relu1: ReLU()
    - fc2: Linear(8, 4)
    - relu2: ReLU()
    - fc3: Linear(4, 1)
    - sigmoid: Sigmoid()

    为什么这样堆叠:
    - 前面几层负责逐步提取更抽象的特征
    - 最后一层负责输出二分类概率
    """

    def __init__(self):
        super().__init__()
        # TODO: 定义第一层
        self.fc1 = nn.Linear(2,8)
        # TODO: 定义第一个 ReLU
        self.relu1 = nn.ReLU()
        # TODO: 定义第二层
        self.fc2 = nn.Linear(8,4)
        # TODO: 定义第二个 ReLU
        self.relu2 = nn.ReLU()
        # TODO: 定义输出层
        self.fc3 = nn.Linear(4,1)
        # TODO: 定义 sigmoid
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        练习 3:
        写前向传播。

        顺序:
        x -> fc1 -> relu1 -> fc2 -> relu2 -> fc3 -> sigmoid
        """
        # TODO
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.fc3(out)
        out = self.sigmoid(out)
        return out


def train_one_epoch(model, loader, criterion, optimizer):
    """
    练习 4:
    训练一个 epoch。

    复习:
    - model.train()
    - for X_batch, y_batch in loader
    - y_batch.reshape(-1, 1)
    - zero_grad / backward / step
    """
    # TODO
    total_loss = 0.0
    model.train()
    for x_batch, y_batch in loader:
        pred = model(x_batch)
        loss = criterion(pred, y_batch.reshape(-1,1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss


def train(model, loader, epochs=20, lr=0.1):
    """
    练习 5:
    多轮训练。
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
    推理阶段。

    先直接返回概率，不做 accuracy。
    """
    # TODO
    model.eval()
    with torch.no_grad():
        pred = model(X)
    
    return pred


def main():
    X, y = make_fake_data()
    loader = build_loader(X, y, batch_size=2)
    model = DeepMLPBinaryClassifier()

    print("训练前预测:")
    print(predict(model, X).reshape(-1))

    history = train(model, loader, epochs=20, lr=0.1)
    print("loss history =", history)

    print("训练后预测:")
    print(predict(model, X).reshape(-1))


if __name__ == "__main__":
    main()
