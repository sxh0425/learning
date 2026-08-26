"""你的实验入口。

这里给你一个最简单的写法模板。
你拿到新数据后，通常就是改这几个地方：
- 数据 X, y
- 模型
- 训练参数
- DataLoader
"""

import torch

from configs.model import transformer_eeg_binary, rnn_eeg_binary
from data.loaders import build_tensor_loader, split_train_val_test_edf_paths
from models.transformer import TransformerBinaryClassifier
from models.sequence import RNNBinaryClassifier
from train import predict_proba, train_binary_classifier
from data.eeg_to_X import build_X_y_from_edf_files
from data.preprocess import standardize_train_val_test
from data.xlsx_read import build_y_from_excel
from evaluation.classification import compute_metrics
from pathlib import Path

def main():
    # 1) 新数据
    # X.shape 例如: (样本数, 时间步, 特征数)
    # y.shape 例如: (样本数,)
    root = Path(__file__).resolve().parent
    datasets_path = root / 'datasets' / 'MCI_or_HC'
    edf_paths = sorted(
        datasets_path.glob("*.edf"),
        key=lambda p: int(p.stem)
        )
    file_labels = build_y_from_excel(
        datasets_path / 'states.xlsx',
        label_column="status",
        label_map={"NORMAL": 0, "MCI": 1}
    )

    train_paths, val_paths, test_paths = split_train_val_test_edf_paths(
        edf_paths,
        file_labels,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=42,
    )

    X_train, y_train = build_X_y_from_edf_files(train_paths, file_labels, window_sec=5, stride_sec=5)
    X_val, y_val = build_X_y_from_edf_files(val_paths, file_labels, window_sec=5, stride_sec=5)
    X_test, y_test = build_X_y_from_edf_files(test_paths, file_labels, window_sec=5, stride_sec=5)
    # 这里得到的 X 是三维数组，形状为 (总窗口数量, 通道数, 每个窗口的采样点数)
    # 这里得到的 y 是一维数组，形状为 (总窗口数量,)

    # 标准化只改变数值大小，不改变 X 的形状
    X_train, X_val, X_test = standardize_train_val_test(X_train, X_val, X_test)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    """rnn_eeg_binary"""
    # 所以要交换第 1 维和第 2 维
    X_train = X_train.transpose(1, 2)
    X_val = X_val.transpose(1, 2)
    X_test = X_test.transpose(1, 2)
    # 2) 选一个模型
    model_cfg = rnn_eeg_binary
    model = RNNBinaryClassifier(
        input_size=model_cfg["input_size"],
        hidden_size=model_cfg["hidden_size"]
    )

    """transformer_eeg_binary"""
    # Transformer 需要的形状是 (样本数, 时间步, 特征数)
    # 现在 X_train / X_test 是 (样本数, 通道数, 时间点数)
    # X_train = X_train.transpose(1, 2)
    # X_val = X_val.transpose(1, 2)
    # X_test = X_test.transpose(1, 2)
    # model = TransformerBinaryClassifier(
    #     d_model=model_cfg["d_model"],
    #     nhead=model_cfg["nhead"],
    #     dim_feedforward=model_cfg["dim_feedforward"],
    #     num_layers=model_cfg["num_layers"]
    # )

    # 3) 训练参数
    train_cfg = {
        "epochs": 1,
        "lr": 0.001,
        "optimizer": "adam",
    }

    # 4) DataLoader
    train_loader = build_tensor_loader(X_train, y_train, batch_size=4, shuffle=True)

    # 5) 训练
    history = train_binary_classifier(model, train_loader, train_cfg)

    # 6) 在验证集上看效果
    val_pred = predict_proba(model, X_val)
    val_metrics = compute_metrics(y_val, val_pred, threshold=0.5)

    # 7) 最后再看测试集效果
    test_pred = predict_proba(model, X_test)
    test_metrics = compute_metrics(y_test, test_pred, threshold=0.5)

    print("loss history:", history)
    print("val_pred.shape:", val_pred.shape)
    print("y_val.shape:", y_val.shape)
    print("val accuracy:", val_metrics["accuracy"])
    print("val precision:", val_metrics["precision"])
    print("val recall:", val_metrics["recall"])
    print("val specificity:", val_metrics["specificity"])
    print("val f1:", val_metrics["f1"])

    print("test_pred.shape:", test_pred.shape)
    print("y_test.shape:", y_test.shape)
    print("test accuracy:", test_metrics["accuracy"])
    print("test precision:", test_metrics["precision"])
    print("test recall:", test_metrics["recall"])
    print("test specificity:", test_metrics["specificity"])
    print("test f1:", test_metrics["f1"])
    print("test TP:", test_metrics["tp"])
    print("test FP:", test_metrics["fp"])
    print("test TN:", test_metrics["tn"])
    print("test FN:", test_metrics["fn"])

if __name__ == "__main__":
    main()
