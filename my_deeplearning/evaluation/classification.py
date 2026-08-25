"""
分类任务评估工具。
"""

import torch


def _to_1d_tensor(x):
    """把输入整理成一维 tensor。"""
    if not torch.is_tensor(x):
        x = torch.tensor(x)
    return x.reshape(-1)


def probability_to_label(pred, threshold=0.5):
    """
    把二分类概率转成 0/1 标签。

    输入:
    - pred.shape 通常是 (batch, 1)

    输出:
    - label.shape 和 pred 相同
    """
    label = (pred >= threshold).float()
    return label


def binary_confusion_counts(y_true, pred, threshold=0.5):
    """计算二分类里的 TP、FP、TN、FN。

    输入:
    - y_true: 真实标签，0 或 1
    - pred: 模型输出的概率

    输出:
    - TP: 真实是 1，预测也是 1
    - FP: 真实是 0，预测却是 1
    - TN: 真实是 0，预测也是 0
    - FN: 真实是 1，预测却是 0
    """
    y_true = _to_1d_tensor(y_true).float()
    pred_label = probability_to_label(pred, threshold=threshold).reshape(-1)

    tp = ((pred_label == 1) & (y_true == 1)).sum().item()
    fp = ((pred_label == 1) & (y_true == 0)).sum().item()
    tn = ((pred_label == 0) & (y_true == 0)).sum().item()
    fn = ((pred_label == 0) & (y_true == 1)).sum().item()

    return tp, fp, tn, fn


def binary_precision(y_true, pred, threshold=0.5):
    """二分类 precision。

    precision = 预测为 1 的样本里，有多少是真的 1
    """
    tp, fp, tn, fn = binary_confusion_counts(y_true, pred, threshold=threshold)
    return tp / (tp + fp + 1e-8)


def binary_recall(y_true, pred, threshold=0.5):
    """二分类 recall。

    recall = 真实为 1 的样本里，有多少被预测对了
    """
    tp, fp, tn, fn = binary_confusion_counts(y_true, pred, threshold=threshold)
    return tp / (tp + fn + 1e-8)


def binary_specificity(y_true, pred, threshold=0.5):
    """二分类 specificity。

    specificity = 真实为 0 的样本里，有多少被预测对了
    """
    tp, fp, tn, fn = binary_confusion_counts(y_true, pred, threshold=threshold)
    return tn / (tn + fp + 1e-8)


def binary_f1(y_true, pred, threshold=0.5):
    """二分类 F1。"""
    precision = binary_precision(y_true, pred, threshold=threshold)
    recall = binary_recall(y_true, pred, threshold=threshold)
    return 2 * precision * recall / (precision + recall + 1e-8)


def binary_accuracy_from_pred(pred, y_true, threshold=0.5):
    """
    根据预测概率和真实标签计算二分类 accuracy。

    输入:
    - pred.shape 通常是 (batch, 1)
    - y_true.shape 通常是 (batch,)
    """
    pred_label = probability_to_label(pred, threshold=threshold).reshape(-1)
    correct = pred_label == y_true
    acc = correct.float().mean().item()
    return acc


def compute_metrics(y_true, pred, threshold=0.5):
    """计算一组二分类指标。

    常用方式:
    - y_true.shape = (样本数,)
    - pred.shape = (样本数, 1)
    """
    y_true = _to_1d_tensor(y_true).float()
    pred = _to_1d_tensor(pred).float()

    tp, fp, tn, fn = binary_confusion_counts(y_true, pred, threshold=threshold)

    metrics = {
        "accuracy": binary_accuracy_from_pred(pred, y_true, threshold=threshold),
        "precision": binary_precision(y_true, pred, threshold=threshold),
        "recall": binary_recall(y_true, pred, threshold=threshold),
        "specificity": binary_specificity(y_true, pred, threshold=threshold),
        "f1": binary_f1(y_true, pred, threshold=threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
    return metrics


def multiclass_accuracy_from_logits(logits, y_true):
    """根据多分类 logits 计算 accuracy。

    输入:
    - logits.shape = (样本数, 类别数)
    - y_true.shape = (样本数,)
    """
    y_true = _to_1d_tensor(y_true).long()
    pred_label = logits.argmax(dim=1)
    acc = (pred_label == y_true).float().mean().item()
    return acc


def binary_accuracy(model, X, y, threshold=0.5):
    """
    使用模型直接计算二分类 accuracy。
    """
    model.eval()
    with torch.no_grad():
        pred = model(X)
    return binary_accuracy_from_pred(pred, y, threshold=threshold)
