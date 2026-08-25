"""
第 10 课: 评估模型准确率

前面你已经学过:
1. 用 DataLoader 分批取数据
2. 用模型做预测
3. 用 loss 训练模型

这一课只加一个新东西:
训练完以后，怎么算 accuracy。

注意:
这还是二分类任务，所以预测值是 0~1 之间的概率。
我们需要把概率变成 0 或 1。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np


def make_fake_data():
    """
    构造二分类数据。

    复习:
    - X.shape = (6, 2)
    - y.shape = (6,)
    """
    X = torch.tensor(
        [
            [0.1, 1.2],
            [1.0, 1.8],
            [1.1, 1.0],
            [2.0, 1.0],
            [2.2, 2.5],
            [3.0, 2.7],
        ],
        dtype=torch.float32,
    )
    y = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.float32)
    return X, y


class SimpleBinaryClassifier(nn.Module):
    """
    和上一课一样的二分类模型。

    练习 1:
    补全模型结构。

    会用到:
    - nn.Linear(2, 1)
    - nn.Sigmoid()
    """

    def __init__(self):
        super().__init__()
        # TODO
        self.linear = nn.Linear(2,1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # TODO
        out = self.linear(x)
        out = self.sigmoid(out)
        return out


def build_loader(X, y, batch_size=2, shuffle=True):
    """
    练习 2:
    构造 DataLoader。

    复习:
    - TensorDataset(X, y)
    - DataLoader(...)
    """
    # TODO
    dataset = TensorDataset(X,y)
    loader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle)
    return loader


def train_one_epoch(model, loader, criterion, optimizer):
    """
    练习 3:
    训练一个 epoch。

    复习:
    - model.train()
    - for X_batch, y_batch in loader:
    - pred = model(X_batch)
    - loss = criterion(pred, y_batch.reshape(-1, 1))
    - zero_grad / backward / step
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


def train(model, loader, epochs=10, lr=0.1):
    """
    练习 4:
    多轮训练。

    复习:
    - nn.BCELoss()
    - optim.SGD(model.parameters(), lr=lr)
    - history.append(...)
    """
    # TODO
    history = []
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr = lr)
    for _ in range(epochs):
        loss = train_one_epoch(model, loader, criterion, optimizer)
        history.append(loss)
    return history


def probability_to_label(pred, threshold=0.5):
    """
    练习 5:
    把概率变成类别。

    例子:
    pred = [0.2, 0.7, 0.9]
    threshold = 0.5
    label = [0, 1, 1]

    会用到:
    - `pred >= threshold`
    - `.float()`
    """
    # TODO

    # label = (pred >= threshold).float() tensor形式的label
    
    label = np.zeros(len(pred))
    for i in range(len(pred)):
        if pred[i] >= threshold:
            label[i] = 1
        else:
            label[i] = 0

    return label


def accuracy_score(pred_label, y_true):
    """
    练习 6:
    计算准确率。

    准确率 = 预测正确的数量 / 总数量

    注意:
    - pred_label 可能是 (6, 1)
    - y_true 是 (6,)
    - 所以可以先把 pred_label reshape 成 (6,)

    会用到:
    - `pred_label.reshape(-1)`
    - `pred_label == y_true`
    - `.float().mean()`
    - `.item()`
    """
    # TODO
    # print(pred_label.shape)
    # print(y_true.label)
    pred_label = pred_label.reshape(-1)
    correct = pred_label == y_true
    acc = correct.float().mean().item() #依旧tensor
    return acc


def evaluate(model, X, y):
    """
    练习 7:
    评估模型。

    会用到:
    - model.eval()
    - torch.no_grad()
    - probability_to_label(...)
    - accuracy_score(...)
    """
    # TODO
    model.eval()
    with torch.no_grad:
        pred = model(X)
        pred_label = probability_to_label(pred)
        acc = accuracy_score(pred_label,y)

    return acc


def main():
    X, y = make_fake_data()
    loader = build_loader(X, y, batch_size=2, shuffle=True)
    model = SimpleBinaryClassifier()

    print("训练前 accuracy =", evaluate(model, X, y))
    history = train(model, loader, epochs=20, lr=0.1)
    print("loss history =", history)
    print("训练后 accuracy =", evaluate(model, X, y))


if __name__ == "__main__":
    main()
