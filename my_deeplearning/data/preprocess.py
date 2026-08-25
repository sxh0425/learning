"""EEG 数据预处理工具。"""


def standardize_train_test(X_train, X_test):
    """用训练集统计量标准化训练集和测试集。

    输入:
    - X_train.shape = (训练样本数, 通道数, 时间点数)
    - X_test.shape = (测试样本数, 通道数, 时间点数)

    输出:
    - X_train_std: 标准化后的训练集
    - X_test_std: 标准化后的测试集

    为什么不用 X_test 自己的均值和标准差:
    - 测试集应该模拟“模型没见过的新数据”
    - 所以测试集只能使用训练集算出来的 mean 和 std
    """
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True)

    X_train_std = (X_train - mean) / (std + 1e-8)
    X_test_std = (X_test - mean) / (std + 1e-8)

    return X_train_std, X_test_std


def standardize_train_val_test(X_train, X_val, X_test):
    """用训练集统计量标准化训练集、验证集和测试集。"""
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True)

    X_train_std = (X_train - mean) / (std + 1e-8)
    X_val_std = (X_val - mean) / (std + 1e-8)
    X_test_std = (X_test - mean) / (std + 1e-8)

    print("标准化后 X_train 均值:", X_train_std.mean())
    print("标准化后 X_train 标准差:", X_train_std.std())
    print("标准化后 X_val 均值:", X_val_std.mean())
    print("标准化后 X_test 均值:", X_test_std.mean())

    return X_train_std, X_val_std, X_test_std
