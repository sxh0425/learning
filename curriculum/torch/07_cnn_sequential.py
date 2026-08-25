"""
第 14 课: 用 Sequential 写 CNN

这一课是上一课的简化版。

你已经学过:
1. 1D CNN 的基本结构
2. Conv1d / MaxPool1d / flatten / Linear
3. 前向传播中一层一层连接

这一课我们换一种更整洁的写法:
- 用 `nn.Sequential` 组织卷积部分
- `forward()` 里只写少量关键步骤

这会更接近你以后看到的实际代码。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def make_fake_data():
    """
    构造一小份 1D 信号数据。

    复习:
    - X.shape = (12, 1, 32)
    - y.shape = (12,)
    """
    X = torch.randn(12, 1, 32)
    y = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.float32)
    return X, y


def build_loader(X, y, batch_size=4, shuffle=True):
    """
    练习 1:
    构造 DataLoader。
    """
    # TODO
    dataset = None
    loader = None
    return loader


class SequentialCNNBinaryClassifier(nn.Module):
    """
    练习 2:
    用 Sequential 组织卷积特征提取部分。

    模型结构:
    - features: 卷积 + 激活 + 池化 + 卷积 + 激活 + 池化
    - fc: 全连接层
    - sigmoid: 二分类输出

    你需要自己算出 flatten 后的维度。
    """

    def __init__(self):
        super().__init__()
        # TODO: 用 Sequential 定义卷积特征提取部分
        self.features = None
        # TODO: 定义全连接层
        self.fc = None
        # TODO: 定义 sigmoid
        self.sigmoid = None

    def forward(self, x):
        """
        练习 3:
        前向传播。

        提示:
        - 先让 x 经过 self.features
        - 再 flatten
        - 再过 fc 和 sigmoid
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
    loader = build_loader(X, y, batch_size=4)
    model = SequentialCNNBinaryClassifier()

    print("训练前预测:")
    print(predict(model, X).reshape(-1))

    history = train(model, loader, epochs=15, lr=0.1)
    print("loss history =", history)

    print("训练后预测:")
    print(predict(model, X).reshape(-1))


if __name__ == "__main__":
    main()
