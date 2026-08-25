"""
序列模型。
"""

import torch.nn as nn


class RNNBinaryClassifier(nn.Module):
    """
    RNN 二分类模型。

    输入:
    - x.shape = (batch, time, input_size)

    输出:
    - out.shape = (batch, 1)
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        output, h_n = self.rnn(x)
        last_hidden = h_n[-1]
        out = self.fc(last_hidden)
        out = self.sigmoid(out)
        return out


class LSTMBinaryClassifier(nn.Module):
    """
    LSTM 二分类模型。

    输入:
    - x.shape = (batch, time, input_size)

    输出:
    - out.shape = (batch, 1)
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        output, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1]
        out = self.fc(last_hidden)
        out = self.sigmoid(out)
        return out
