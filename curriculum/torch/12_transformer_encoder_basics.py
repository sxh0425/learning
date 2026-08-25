"""
第 19 课: Transformer Encoder 入门

这一课不手写 Attention 原理，直接学习 PyTorch 的 TransformerEncoder。

模型任务:
给一段序列做二分类。

输入:
- X.shape = (batch, time, feature)
- 本课中 X.shape = (12, 6, 8)

模型主线:
X
-> TransformerEncoder
-> 对 time 维做 mean pooling
-> Linear
-> Sigmoid

每一步 shape:
1. 输入 X:
   (batch, time, feature) = (12, 6, 8)

2. TransformerEncoder 输出:
   (batch, time, feature) = (12, 6, 8)
   注意: Transformer 不改变最后一维 d_model。

3. mean pooling:
   对 dim=1，也就是 time 维取平均。
   (12, 6, 8) -> (12, 8)

4. Linear(8, 1):
   (12, 8) -> (12, 1)

5. Sigmoid:
   (12, 1) -> (12, 1)
   输出可以理解成属于类别 1 的概率。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def make_fake_sequence_data():
    """
    构造假的序列数据。

    X.shape = (12, 6, 8)

    含义:
    - 12 条样本
    - 每条样本 6 个时间步
    - 每个时间步 8 个特征

    Transformer 里通常把最后一维叫 d_model。
    所以这里:
    - d_model = 8
    """
    X = torch.randn(12, 6, 8)
    y = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.float32)
    return X, y


def build_loader(X, y, batch_size=3, shuffle=True):
    """
    练习 1:
    构造 DataLoader。

    输入:
    - X.shape = (12, 6, 8)
    - y.shape = (12,)

    输出:
    - 每个 X_batch.shape = (batch_size, 6, 8)
    - 每个 y_batch.shape = (batch_size,)
    """
    # TODO
    dataset = None
    loader = None
    return loader


class TransformerBinaryClassifier(nn.Module):
    """
    练习 2:
    定义 Transformer Encoder 二分类模型。

    结构:
    - encoder_layer: TransformerEncoderLayer
    - encoder: TransformerEncoder
    - fc: Linear(8, 1)
    - sigmoid: Sigmoid()

    参数:
    - d_model=8: 每个时间步的特征长度
    - nhead=2: 多头注意力头数，8 可以被 2 整除
    - dim_feedforward=16: Transformer 内部前馈网络隐藏维度
    - num_layers=2: 堆叠 2 层 TransformerEncoderLayer
    - batch_first=True: 输入是 (batch, time, feature)
    """

    def __init__(self):
        super().__init__()

        # TODO: 定义单层 Transformer Encoder Layer
        # 输入 shape:  (batch, time, 8)
        # 输出 shape:  (batch, time, 8)
        self.encoder_layer = None

        # TODO: 堆叠 Transformer Encoder
        # 输入 shape:  (batch, time, 8)
        # 输出 shape:  (batch, time, 8)
        self.encoder = None

        # TODO: 定义全连接层
        # 输入 shape:  (batch, 8)
        # 输出 shape:  (batch, 1)
        self.fc = None

        # TODO: 定义 sigmoid
        # 输入 shape:  (batch, 1)
        # 输出 shape:  (batch, 1)
        self.sigmoid = None

    def forward(self, x):
        """
        练习 3:
        写前向传播。

        输入:
        - x.shape = (batch, time, 8)

        步骤:
        1. 经过 encoder
           out.shape = (batch, time, 8)

        2. 对 time 维平均
           out.mean(dim=1)
           shape: (batch, time, 8) -> (batch, 8)

        3. 经过 fc
           shape: (batch, 8) -> (batch, 1)

        4. 经过 sigmoid
           shape: (batch, 1) -> (batch, 1)
        """
        # TODO
        out = None
        return out


def train_one_epoch(model, loader, criterion, optimizer):
    """
    练习 4:
    训练一个 epoch。

    每个 batch:
    - X_batch.shape = (batch_size, 6, 8)
    - y_batch.shape = (batch_size,)
    - pred.shape = (batch_size, 1)
    - y_batch.reshape(-1, 1).shape = (batch_size, 1)
    """
    # TODO
    total_loss = 0.0
    return total_loss


def train(model, loader, epochs=15, lr=0.01):
    """
    练习 5:
    多轮训练。

    复习:
    - nn.BCELoss()
    - optim.Adam(model.parameters(), lr=lr)

    注意:
    Transformer 通常更常用 Adam，而不是 SGD。
    """
    # TODO
    history = []
    return history


def predict(model, X):
    """
    练习 6:
    推理。

    输入:
    - X.shape = (12, 6, 8)

    输出:
    - pred.shape = (12, 1)
    """
    # TODO
    pred = None
    return pred


def main():
    X, y = make_fake_sequence_data()
    loader = build_loader(X, y, batch_size=3)
    model = TransformerBinaryClassifier()

    print("X.shape =", X.shape)
    print("训练前预测:")
    print(predict(model, X).reshape(-1))

    history = train(model, loader, epochs=15, lr=0.01)
    print("loss history =", history)

    print("训练后预测:")
    print(predict(model, X).reshape(-1))


if __name__ == "__main__":
    main()
