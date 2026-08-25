# EEG 的 X 得到之后，不同模型怎么变换

我们现在从 EDF 切窗后，先得到一个最通用的 EEG 数据形状：

```python
X.shape = (样本数, 通道数, 时间点数)
```

例如：

```python
X.shape = (1000, 19, 1280)
```

意思是：

- `1000`：一共有 1000 个窗口样本
- `19`：每个窗口有 19 个 EEG 通道
- `1280`：每个窗口有 1280 个时间点

这个形状不是所有模型都能直接用。不同模型对输入形状的要求不同。

## 1. MLP

MLP 不理解“通道”和“时间”的结构。

它只需要二维输入：

```python
X.shape = (样本数, 特征数)
```

所以要把每个 EEG 窗口压平：

```python
X = X.reshape(X.shape[0], -1)
```

如果原来是：

```python
X.shape = (1000, 19, 1280)
```

变换后是：

```python
X.shape = (1000, 24320)
```

因为：

```python
19 * 1280 = 24320
```

这时 MLP 的 `input_dim` 应该是：

```python
input_dim = 24320
```

## 2. 1D CNN

1D CNN 很适合处理 EEG 这种“通道 + 时间”的数据。

它常用的输入形状就是：

```python
X.shape = (样本数, 通道数, 时间点数)
```

所以如果你的 X 已经是：

```python
X.shape = (1000, 19, 1280)
```

通常不需要变形，可以直接用。

这时 CNN 的 `in_channels` 应该是：

```python
in_channels = 19
```

## 3. RNN / LSTM

RNN 和 LSTM 是序列模型。

它们更习惯输入：

```python
X.shape = (样本数, 时间步, 每个时间步的特征数)
```

也就是：

```python
X.shape = (样本数, 时间点数, 通道数)
```

所以要把：

```python
X.shape = (1000, 19, 1280)
```

变成：

```python
X.shape = (1000, 1280, 19)
```

代码是：

```python
X = X.transpose(1, 2)
```

这时 LSTM / RNN 的 `input_size` 应该是：

```python
input_size = 19
```

## 4. Transformer

Transformer 也把 EEG 看成一个时间序列。

它需要：

```python
X.shape = (样本数, 时间步, 特征数)
```

所以和 LSTM 一样，需要：

```python
X = X.transpose(1, 2)
```

从：

```python
X.shape = (1000, 19, 1280)
```

变成：

```python
X.shape = (1000, 1280, 19)
```

这时 Transformer 的 `d_model` 应该是：

```python
d_model = 19
```

这里的 `19` 是每个时间点上的特征数，也就是 19 个 EEG 通道。

## 5. y 怎么处理

不管用什么模型，`y` 通常保持一维：

```python
y.shape = (样本数,)
```

例如：

```python
y.shape = (1000,)
```

如果是二分类训练，进入 loss 前有时会变成：

```python
y.reshape(-1, 1)
```

这是为了和模型输出对齐：

```python
pred.shape = (样本数, 1)
y.shape = (样本数, 1)
```

## 6. numpy 转 torch

从数据处理函数得到的 X 和 y 通常是 numpy 数组。

进入 PyTorch 前要转成 tensor：

```python
import torch

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
```

然后再根据模型决定是否变形。

## 7. 总结表

| 模型 | 输入形状 | 需要怎么变 |
|---|---|---|
| MLP | `(样本数, 特征数)` | `X.reshape(X.shape[0], -1)` |
| 1D CNN | `(样本数, 通道数, 时间点数)` | 通常不用变 |
| RNN | `(样本数, 时间点数, 通道数)` | `X.transpose(1, 2)` |
| LSTM | `(样本数, 时间点数, 通道数)` | `X.transpose(1, 2)` |
| Transformer | `(样本数, 时间点数, 通道数)` | `X.transpose(1, 2)` |

一句话记忆：

```text
MLP 要压平。
CNN 保留通道和时间。
RNN/LSTM/Transformer 要把时间放在中间。
```

