"""
第 13 课: 1D CNN 入门

这一课开始接触卷积网络。

为什么先学 1D CNN:
- EEG 本质上是时间序列信号
- 1D 卷积可以先学“信号上的局部模式”
- 后面学 EEG 会更顺

你先记住:
1. Conv1d 可以提取局部特征
2. Pooling 可以压缩长度
3. 最后接 Linear 做分类

模型主线:
输入信号 -> 卷积 -> 激活 -> 池化 -> 卷积 -> 激活 -> 展平 -> 全连接 -> 输出
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def make_fake_data():
    """
    构造一份假的 1D 信号数据。

    形状说明:
    - X.shape = (12, 1, 32)
      12 条样本
      每条样本 1 个通道
      每条信号长度 32
    - y.shape = (12,)

    你前面已经见过:
    - shape
    - batch
    - 二分类标签
    """
    X = torch.randn(12, 1, 32)
    y = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.float32)
    return X, y


def build_loader(X, y, batch_size=4, shuffle=True):
    """
    练习 1:
    把数据打包成 DataLoader。

    复习:
    - TensorDataset(X, y)
    - DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    """
    # TODO
    dataset = TensorDataset(X,y)
    loader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle)
    return loader


class CNNBinaryClassifier(nn.Module):
    """
    练习 2:
    定义一个最小 1D CNN 二分类模型。

    模型结构:
    - conv1: Conv1d(1, 8, kernel_size=3)
    - relu1: ReLU()
    - pool1: MaxPool1d(kernel_size=2)
    - conv2: Conv1d(8, 16, kernel_size=3)
    - relu2: ReLU()
    - pool2: MaxPool1d(kernel_size=2)
    - flatten: 展平
    - fc: Linear(16 * ?, 1)
    - sigmoid: Sigmoid()

    注意:
    - 这里的 `?` 需要你自己算一算
    - 这是 CNN 很重要的一步: 计算每一层输出 shape
    """ 

    def __init__(self):
        super().__init__()
        # TODO: 定义第一层卷积
        self.conv1 = nn.Conv1d(1,8,kernel_size = 3) #输入的通道数是1 ，然后输出的是8，相当于提取了八种不同的特征
        # TODO: 定义第一个 ReLU
        self.relu1 = nn.ReLU()
        # TODO: 定义第一个池化层
        self.pool1 = nn.MaxPool1d(kernel_size = 2)
        # TODO: 定义第二层卷积
        self.conv2 = nn.Conv1d(8,16,kernel_size = 3)
        # TODO: 定义第二个 ReLU
        self.relu2 = nn.ReLU()
        # TODO: 定义第二个池化层
        self.pool2 = nn.MaxPool1d(kernel_size = 2)
        # TODO: 定义全连接层
        self.fc = nn.Linear(96,1)
        # TODO: 定义 sigmoid
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        练习 3:
        写前向传播。

        顺序:
        x -> conv1 -> relu1 -> pool1 -> conv2 -> relu2 -> pool2 -> flatten -> fc -> sigmoid

        提示:
        - `x.flatten(start_dim=1)` 可以把除 batch 维以外的维度拉平
        """
        # TODO
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.pool1(out)
        out = self.conv2(out)
        out = self.relu2(out)
        out = self.pool2(out)
        out = self.fc(out.flatten(1))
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


def train(model, loader, epochs=15, lr=0.1):
    """
    练习 5:
    多轮训练。
    """
    # TODO
    history = []
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(),lr = lr)
    for _ in range(epochs):
        loss = train_one_epoch(model, loader, criterion,optimizer)
        history.append(loss)

    return history


def predict(model, X):
    """
    练习 6:
    推理阶段。

    先只返回概率，不做 accuracy。
    """
    # TODO
    model.eval()
    with torch.no_grad():
        pred = model(X)
    return pred


def main():
    X, y = make_fake_data()
    loader = build_loader(X, y, batch_size=4)
    model = CNNBinaryClassifier()

    print("训练前预测:")
    print(predict(model, X).reshape(-1))

    history = train(model, loader, epochs=15, lr=0.1)
    print("loss history =", history)

    print("训练后预测:")
    print(predict(model, X).reshape(-1))


if __name__ == "__main__":
    main()
