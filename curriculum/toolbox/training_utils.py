"""
训练工具函数草稿

这个文件会逐步沉淀我们反复写过的代码。

现在先放最基础的二分类版本。
后面我们会继续扩展:
- 多分类
- 回归
- accuracy
- checkpoint
- EEG 数据工具
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def build_tensor_loader(X, y, batch_size=32, shuffle=True):
    """
    把 X 和 y 打包成 DataLoader。

    输入:
    - X: 特征张量
    - y: 标签张量

    输出:
    - loader: 可以按 batch 取数据
    """
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader


def train_binary_one_epoch(model, loader, criterion, optimizer):
    """
    二分类训练一个 epoch。

    要求:
    - model(X_batch).shape = (batch_size, 1)
    - y_batch.shape 通常是 (batch_size,)
    """
    model.train()
    total_loss = 0.0

    for X_batch, y_batch in loader:
        pred = model(X_batch)
        loss = criterion(pred, y_batch.reshape(-1, 1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss


def train_binary_model(model, loader, epochs=20, lr=0.001):
    """
    最基础的二分类训练函数。

    注意:
    - 这是工具函数，不是每次都要重新手写
    - 后面课程重点会放在 model class
    """
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = []

    for _ in range(epochs):
        loss = train_binary_one_epoch(model, loader, criterion, optimizer)
        history.append(loss)

    return history


def predict_proba(model, X):
    """
    返回二分类概率。
    """
    model.eval()
    with torch.no_grad():
        pred = model(X)
    return pred


def binary_accuracy(model, X, y, threshold=0.5):
    """
    计算二分类 accuracy。

    这个指标先作为工具函数使用，不在主线里反复写。
    """
    pred = predict_proba(model, X)
    pred_label = (pred >= threshold).float().reshape(-1)
    correct = pred_label == y
    acc = correct.float().mean().item()
    return acc
