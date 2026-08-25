"""
第 15 课: RNN / LSTM 入门

这一课开始接触“序列模型”。

为什么学它:
- EEG 是时间序列
- 序列里前后有顺序
- RNN / LSTM 就是专门处理这类数据的

你先记住:
1. MLP 更像“看一条表”
2. CNN 更像“抓局部模式”
3. RNN / LSTM 更像“按时间顺序看数据”

这一课先不追求完全学透，只先把输入形状和基本结构看懂。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def make_fake_data():
    """
    构造一小份序列数据。

    形状说明:
    - X.shape = (10, 5, 3)
      10 条样本
      每条样本有 5 个时间步
      每个时间步有 3 个特征
    - y.shape = (10,)

    你可以先把它理解成:
    - 10 段信号
    - 每段信号被切成 5 个小片段
    - 每个小片段有 3 个数
    """
    X = torch.randn(10, 5, 3)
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
    loader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle)
    return loader


class RNNBinaryClassifier(nn.Module):
    """
    练习 2:
    定义一个最小 RNN 二分类模型。

    模型结构:
    - rnn: RNN(input_size=3, hidden_size=8, batch_first=True)
    - fc: Linear(8, 1)
    - sigmoid: Sigmoid()

    先记住:
    - input_size = 每个时间步有几个特征
    - hidden_size = RNN 内部记忆的大小
    """

    def __init__(self):
        super().__init__()
        # TODO: 定义 RNN
        self.rnn = None
        # TODO: 定义全连接层
        self.fc = None
        # TODO: 定义 sigmoid
        self.sigmoid = None

    def forward(self, x):
        """
        练习 3:
        写前向传播。

        提示:
        - RNN 的输出一般会返回:
          1. 所有时间步的输出
          2. 最后一个隐藏状态
        - 我们这里只取最后一个隐藏状态做分类
        """
        # TODO
        out = None
        return out


def train_one_epoch(model, loader, criterion, optimizer):
    """
    练习 4:
    训练一个 epoch。
    """
    # TODO
    total_loss = 0.0
    return total_loss


def train(model, loader, epochs=15, lr=0.1):
    """
    练习 5:
    多轮训练。
    """
    # TODO
    history = []
    return history


def predict(model, X):
    """
    练习 6:
    推理阶段。
    """
    # TODO
    pred = None
    return pred


def main():
    X, y = make_fake_data()
    loader = build_loader(X, y, batch_size=2)
    model = RNNBinaryClassifier()

    print("训练前预测:")
    print(predict(model, X).reshape(-1))

    history = train(model, loader, epochs=15, lr=0.1)
    print("loss history =", history)

    print("训练后预测:")
    print(predict(model, X).reshape(-1))


if __name__ == "__main__":
    main()
