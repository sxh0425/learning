"""统一训练入口。"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from utils.config import require_keys


def train_binary_one_epoch(model, loader, criterion, optimizer, epoch=None):
    """训练二分类模型 1 个 epoch。"""
    model.train()
    total_loss = 0.0

    desc = "训练 batch" if epoch is None else f"第 {epoch} 个 epoch"

    for X_batch, y_batch in tqdm(loader, desc=desc, leave=False):
        pred = model(X_batch)
        loss = criterion(pred, y_batch.reshape(-1, 1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss


def train_binary_classifier(model, loader, train_cfg):
    """训练二分类模型。

    train_cfg 必须包含:
    - epochs
    - lr
    - optimizer
    """
    require_keys(train_cfg, ["epochs", "lr", "optimizer"], "train_cfg")
    criterion = nn.BCELoss()

    if train_cfg["optimizer"] == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=train_cfg["lr"])
    elif train_cfg["optimizer"] == "adam":
        optimizer = optim.Adam(model.parameters(), lr=train_cfg["lr"])
    else:
        raise ValueError("optimizer 只能是 'sgd' 或 'adam'")

    history = []
    for epoch in tqdm(range(train_cfg["epochs"]), desc="训练 epoch"):
        loss = train_binary_one_epoch(model, loader, criterion, optimizer, epoch=epoch + 1)
        history.append(loss)

    return history


def predict_proba(model, X):
    """输出概率预测。"""
    model.eval()
    with torch.no_grad():
        pred = model(X)
    return pred
