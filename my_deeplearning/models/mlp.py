"""
MLP 模型。
"""

import torch.nn as nn


class MLPBinaryClassifier(nn.Module):
    """
    二分类 MLP。

    输入:
    - x.shape = (batch, input_dim)

    输出:
    - out.shape = (batch, 1)
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)
