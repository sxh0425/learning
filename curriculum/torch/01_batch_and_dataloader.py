"""
第 8 课: batch 和 DataLoader

这一课只做一件事:
让你看懂数据是怎么一批一批喂给模型的。

你要重点记住:
1. sample = 一条样本
2. batch = 一批样本
3. label = 标签
4. DataLoader = 按批次把数据取出来

这一课是练习版，关键代码留给你写。
"""

import torch
from torch.utils.data import TensorDataset, DataLoader


def make_fake_data():
    """
    构造一小份假数据。

    这里的形状很重要:
    - X.shape = (6, 2)
    - y.shape = (6,)

    你前面学过:
    - `shape` 表示每一维的长度
    - 二维数据常常表示: 样本数 x 特征数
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


def build_dataset(X, y):
    """
    练习 1:
    把 X 和 y 组合成一个数据集。

    会用到的函数:
    - `TensorDataset(X, y)`

    你可以先把它理解成:
    - 第 0 条样本 = X[0], y[0]
    - 第 1 条样本 = X[1], y[1]
    """
    # TODO: 返回一个 TensorDataset
    dataset = TensorDataset(X,y)
    return dataset


def build_loader(dataset, batch_size=2, shuffle=False):
    """
    练习 2:
    用 DataLoader 把数据分成 batch。

    会用到的函数:
    - `DataLoader(dataset, batch_size=..., shuffle=...)`

    参数说明:
    - batch_size = 每次取几条样本
    - shuffle = 是否打乱顺序
    """
    # TODO: 返回一个 DataLoader
    loader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle)
    return loader


def inspect_batches(loader):
    """
    练习 3:
    把每个 batch 打印出来。

    你前面已经学过:
    - `for`
    - `shape`
    - `print`

    这一步就是为了看:
    - 每个 batch 里有几条样本
    - 每条样本有几个特征
    """
    # TODO: 遍历 loader，打印每个 batch
    for step, batch in enumerate(loader):
        x_batch, y_batch = batch
        print(x_batch)
        print(y_batch)


def main():
    X, y = make_fake_data()
    dataset = build_dataset(X, y)
    loader = build_loader(dataset, batch_size=2, shuffle=False)

    print("dataset length =", len(dataset))
    inspect_batches(loader)


if __name__ == "__main__":
    main()
