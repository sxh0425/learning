"""
Attention 和 Transformer 模型。
"""

import torch.nn as nn


class AttentionBinaryClassifier(nn.Module):
    """
    MultiheadAttention 二分类模型。

    输入:
    - x.shape = (batch, time, embed_dim)

    输出:
    - out.shape = (batch, 1)
    """

    def __init__(self, embed_dim, num_heads): #这个embed_dim就是样本的特征数
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.fc = nn.Linear(embed_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn_out, attn_weight = self.attention(x, x, x)
        seq_feature = attn_out.mean(dim=1)
        out = self.fc(seq_feature)
        out = self.sigmoid(out)
        return out


class TransformerBinaryClassifier(nn.Module):
    """
    Transformer Encoder 二分类模型。

    输入:
    - x.shape = (batch, time, d_model)，这个d_model是特征数

    输出:
    - out.shape = (batch, 1)

    nhead是头数，然后需要可以整除

    dim_feedforward是隐藏层数

    num_layers是transformer的堆叠层数
    """

    def __init__(self, d_model, nhead, dim_feedforward, num_layers):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.encoder(x)
        seq_feature = out.mean(dim=1)
        out = self.fc(seq_feature)
        out = self.sigmoid(out)
        return out
