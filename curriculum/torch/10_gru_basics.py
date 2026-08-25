"""
第 17 课: GRU 入门

这一课继续学习序列模型。

你已经接触过:
- RNN: 最基础的序列记忆模型
- LSTM: 有隐藏状态 h_n 和细胞状态 c_n

这一课学习 GRU:
- GRU 可以理解成 LSTM 的简化版
- 它也适合处理时间序列
- 但它没有 c_n，只返回 output 和 h_n

主线:
序列 X -> GRU -> 最后隐藏状态 -> Linear -> Sigmoid

你先重点掌握:
1. GRU 的输入 shape
2. GRU 返回什么
3. 怎么用 h_n[-1] 做分类
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def make_fake_sequence_data():
    """
    构造假的序列数据。

    X.shape = (12, 6, 4)

    含义:
    - 12 条样本
    - 每条样本 6 个时间步
    - 每个时间步 4 个特征

    对应 GRU 参数:
    - input_size = 4
    """
    X = torch.randn(12, 6, 4)
    y = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.float32)
    return X, y


def build_loader(X, y, batch_size=3, shuffle=True):
    """
    练习 1:
    构造 DataLoader。

    复习:
    - TensorDataset(X, y)
    - DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    """
    # TODO
    dataset = None
    loader = None
    return loader


class GRUBinaryClassifier(nn.Module):
    """
    练习 2:
    定义一个 GRU 二分类模型。

    模型结构:
    - gru: GRU(input_size=4, hidden_size=8, batch_first=True)
    - fc: Linear(8, 1)
    - sigmoid: Sigmoid()

    和 LSTM 的区别:
    - LSTM 返回 output, (h_n, c_n)
    - GRU 返回 output, h_n
    """

    def __init__(self):
        super().__init__()
        # TODO: 定义 GRU
        self.gru = None
        # TODO: 定义全连接层
        self.fc = None
        # TODO: 定义 sigmoid
        self.sigmoid = None

    def forward(self, x):
        """
        练习 3:
        写前向传播。

        GRU 返回:
        - output: 每个时间步的输出
        - h_n: 最后的隐藏状态

        提示:
        - output, h_n = self.gru(x)
        - last_hidden = h_n[-1]
        - out = self.fc(last_hidden)
        - out = self.sigmoid(out)
        """
        # TODO
        out = None
        return out


def train_one_epoch(model, loader, criterion, optimizer):
    """
    练习 4:
    训练一个 epoch。

    复习:
    - model.train()
    - for X_batch, y_batch in loader
    - pred = model(X_batch)
    - loss = criterion(pred, y_batch.reshape(-1, 1))
    - zero_grad / backward / step
    """
    # TODO
    total_loss = 0.0
    return total_loss


def train(model, loader, epochs=15, lr=0.05):
    """
    练习 5:
    多轮训练。

    复习:
    - nn.BCELoss()
    - optim.SGD(model.parameters(), lr=lr)
    - history.append(loss)
    """
    # TODO
    history = []
    return history


def predict(model, X):
    """
    练习 6:
    推理。

    复习:
    - model.eval()
    - with torch.no_grad():
    """
    # TODO
    pred = None
    return pred


def main():
    X, y = make_fake_sequence_data()
    loader = build_loader(X, y, batch_size=3)
    model = GRUBinaryClassifier()

    print("X.shape =", X.shape)
    print("训练前预测:")
    print(predict(model, X).reshape(-1))

    history = train(model, loader, epochs=15, lr=0.05)
    print("loss history =", history)

    print("训练后预测:")
    print(predict(model, X).reshape(-1))


if __name__ == "__main__":
    main()
