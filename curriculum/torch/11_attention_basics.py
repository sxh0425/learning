"""
第 18 课: Attention 入门

这一课开始进入 Transformer 的核心思想: Attention。

为什么要学 Attention:
- Transformer 的核心就是 Attention
- LLM、大模型、很多 EEG Transformer 模型都离不开它
- 研究生阶段读论文时经常会看到 Attention / Self-Attention

这一课先不手写完整公式，先用 PyTorch 模块建立直觉。

你先记住:
1. RNN 是按时间一步一步看
2. Attention 是让每个位置直接看其他位置
3. Self-Attention 是序列自己和自己做注意力

输入形状:
X.shape = (batch, time, feature)

主线:
序列 X -> MultiheadAttention -> 取平均 -> Linear -> Sigmoid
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

    注意:
    这里 feature=8，是为了配合 attention 的 embed_dim=8。
    """
    X = torch.randn(12, 6, 8)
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
    dataset = TensorDataset(X,y)
    loader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle)
    return loader


class AttentionBinaryClassifier(nn.Module):
    """
    练习 2:
    定义一个最小 Attention 二分类模型。

    模型结构:
    - attention: MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
    - fc: Linear(8, 1)
    - sigmoid: Sigmoid()

    参数解释:
    - embed_dim=8: 每个时间步的特征长度是 8
    - num_heads=2: 用 2 个注意力头同时看序列
    - batch_first=True: 输入是 (batch, time, feature)
    """

    def __init__(self):
        super().__init__()
        # TODO: 定义 MultiheadAttention
        self.attention = nn.MultiheadAttention(embed_dim = 8, num_heads = 2, batch_first = True)
        # TODO: 定义全连接层
        self.fc = nn.Linear(8,1)
        # TODO: 定义 sigmoid
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        练习 3:
        写前向传播。

        Self-Attention 的意思:
        query, key, value 都来自同一个 x。

        提示:
        - attn_out, attn_weight = self.attention(x, x, x)
        - attn_out.shape = (batch, time, feature)
        - 用 `attn_out.mean(dim=1)` 得到整段序列的表示
        - 再接 fc 和 sigmoid
        """
        # TODO
        attn_out, attn_weight = self.attention(x, x, x) #说明Q K V全部来自x，自注意力机制
        out = attn_out.mean(dim = 1)
        out = self.fc(out)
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
    - loss = criterion(pred, y_batch.reshape(-1, 1))
    - zero_grad / backward / step
    - total_loss += loss.item()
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


def train(model, loader, epochs=15, lr=0.05):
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
    optimizer = optim.SGD(model.parameters(),lr = lr)
    for _ in range(epochs):
        loss = train_one_epoch(model, loader, criterion=criterion, optimizer=optimizer)
        history.append(loss)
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
    model.eval()
    with torch.no_grad():
        pred = model(X)
    return pred


def main():
    X, y = make_fake_sequence_data()
    loader = build_loader(X, y, batch_size=3)
    model = AttentionBinaryClassifier()

    print("X.shape =", X.shape)
    print("训练前预测:")
    print(predict(model, X).reshape(-1))

    history = train(model, loader, epochs=15, lr=0.05)
    print("loss history =", history)

    print("训练后预测:")
    print(predict(model, X).reshape(-1))


if __name__ == "__main__":
    main()
