"""DataLoader 工具。"""

import random

from torch.utils.data import DataLoader, TensorDataset


def build_tensor_loader(X, y, batch_size, shuffle):
    """把张量 X 和 y 打包成 DataLoader。"""
    if len(X) != len(y):
        raise ValueError("X 和 y 的样本数必须一致")
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader


def split_train_test_edf_paths(edf_paths, file_labels, test_ratio, seed):
    """按 EDF 文件划分训练集和测试集。

    为什么按 EDF 文件划分:
    - 一个 EDF 会切出很多窗口
    - 同一个 EDF 的窗口不能同时出现在训练集和测试集
    - 否则测试结果会虚高

    输入:
    - edf_paths: 所有 EDF 路径
    - file_labels: 每个 EDF 文件对应的标签
    - test_ratio: 测试集比例，比如 0.2
    - seed: 随机种子，保证每次划分结果一致

    输出:
    - train_paths: 训练集 EDF 路径
    - test_paths: 测试集 EDF 路径
    """
    label_to_paths = {}

    for edf_path in edf_paths:
        file_number = int(edf_path.stem)
        label = file_labels[file_number - 1]
        label_to_paths.setdefault(label, []).append(edf_path)
        """
        得到类似于这种的字典，就是把同一个标签的 EDF 文件放在一起:
        label_to_paths = {
                            0: [1.edf, 4.edf, 5.edf],
                            1: [2.edf, 3.edf, 6.edf],
                        }
        """

    rng = random.Random(seed)
    train_paths = []
    test_paths = []

    for label, paths in label_to_paths.items():
        paths = paths.copy()
        rng.shuffle(paths) #使用随机种子seed打乱paths的顺序，保证每次划分结果一致

        test_count = int(len(paths) * test_ratio)

        test_paths.extend(paths[:test_count])
        train_paths.extend(paths[test_count:])

    train_paths = sorted(train_paths, key=lambda path: int(path.stem))
    test_paths = sorted(test_paths, key=lambda path: int(path.stem))

    return train_paths, test_paths


def split_train_val_test_edf_paths(edf_paths, file_labels, val_ratio, test_ratio, seed):
    """按 EDF 文件划分训练集、验证集和测试集。

    三个集合的作用:
    - train: 用来训练模型
    - val: 用来比较不同参数
    - test: 最后只用一次，用来报告最终结果
    """
    label_to_paths = {}

    for edf_path in edf_paths:
        file_number = int(edf_path.stem)
        label = file_labels[file_number - 1]
        label_to_paths.setdefault(label, []).append(edf_path)

    rng = random.Random(seed)
    train_paths = []
    val_paths = []
    test_paths = []

    for label, paths in label_to_paths.items():
        paths = paths.copy()
        rng.shuffle(paths)

        test_count = int(len(paths) * test_ratio)
        val_count = int(len(paths) * val_ratio)

        test_paths.extend(paths[:test_count])
        val_paths.extend(paths[test_count:test_count + val_count])
        train_paths.extend(paths[test_count + val_count:])

    train_paths = sorted(train_paths, key=lambda path: int(path.stem))
    val_paths = sorted(val_paths, key=lambda path: int(path.stem))
    test_paths = sorted(test_paths, key=lambda path: int(path.stem))

    return train_paths, val_paths, test_paths
