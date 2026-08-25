"""
第 16 课: LSTM 入门

这一课从 RNN 继续往前走。

为什么学 LSTM:
- 普通 RNN 容易忘记较早的信息
- LSTM 加入了更强的“记忆控制”
- 在时间序列、语音、EEG、文本等任务中都很常见

你先不用完全理解 LSTM 的门控公式。
这一课先掌握:
1. LSTM 的输入 shape
2. LSTM 的输出是什么
3. 如何取最后隐藏状态做二分类

主线:
序列 X -> LSTM -> 最后隐藏状态 -> Linear -> Sigmoid
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def make_fake_sequence_data():
    """
    构造一份假的序列数据。

    X.shape = (12, 6, 4)

    含义:
    - 12 条样本
    - 每条样本 6 个时间步
    - 每个时间步 4 个特征

    对应 LSTM 参数:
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
    dataset = TensorDataset(X,y)
    loader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle)
    return loader


class LSTMBinaryClassifier(nn.Module):
    """
    练习 2:
    定义一个 LSTM 二分类模型。

    模型结构:
    - lstm: LSTM(input_size=4, hidden_size=8, batch_first=True)
    - fc: Linear(8, 1)
    - sigmoid: Sigmoid()

    参数解释:
    - input_size=4: 每个时间步有 4 个特征
    - hidden_size=8: LSTM 最后输出的隐藏状态长度是 8
    - batch_first=True: 输入使用 (batch, time, feature)
    """

    def __init__(self):
        super().__init__()
        # TODO: 定义 LSTM
        self.lstm = nn.LSTM(input_size = 4, hidden_size = 8, batch_first = True)
        # TODO: 定义全连接层
        self.fc = nn.Linear(8,1)
        # TODO: 定义 sigmoid
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        练习 3:
        写前向传播。

        LSTM 返回:
        - output: 每个时间步的输出
        - (h_n, c_n): 最后的隐藏状态和细胞状态

        这节课我们只用 h_n。

        提示:
        - output, (h_n, c_n) = self.lstm(x)
        - last_hidden = h_n[-1]
        - out = self.fc(last_hidden)
        - out = self.sigmoid(out)
        """
        # TODO
        out,(h_n, c_n) = self.lstm(x)
        out1 = h_n[-1]
        out2 = self.fc(out1)
        out3 = self.sigmoid(out2)
        return out3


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
        loss = criterion(pred, y_batch.reshape(-1, 1))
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
    - history.append(loss)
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
    model = LSTMBinaryClassifier()

    print("X.shape =", X.shape)
    print("训练前预测:")
    print(predict(model, X).reshape(-1))

    history = train(model, loader, epochs=15, lr=0.05)
    print("loss history =", history)

    print("训练后预测:")
    print(predict(model, X).reshape(-1))


if __name__ == "__main__":
    main()
