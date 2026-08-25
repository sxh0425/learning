"""
原理课 1: 手写极简 RNN 单步递推

这一课不追求写完整 RNN，也不追求工业代码。
目标只有一个:
看懂 RNN 内部最核心的一步到底在算什么。

RNN 的核心公式:

    h_t = tanh(x_t @ W_x + h_{t-1} @ W_h + b)

你可以先这样理解:
- x_t: 当前时间步输入
- h_{t-1}: 上一个时间步留下的记忆
- h_t: 当前时间步更新后的记忆
- W_x: 处理当前输入的权重
- W_h: 处理上一时刻记忆的权重
- b: 偏置

这节课会帮助你理解:
为什么 PyTorch 里 `nn.RNN(input_size=3, hidden_size=8)` 需要这两个参数。
"""

import torch


def make_one_sequence():
    """
    构造一条很小的序列。

    x.shape = (5, 3)

    含义:
    - 5 个时间步
    - 每个时间步 3 个特征

    这对应 PyTorch RNN 里的:
    - seq_len = 5
    - input_size = 3
    """
    x = torch.tensor(
        [
            [0.1, 0.2, 0.3],
            [0.2, 0.1, 0.4],
            [0.3, 0.5, 0.2],
            [0.4, 0.3, 0.1],
            [0.5, 0.4, 0.2],
        ],
        dtype=torch.float32,
    )
    return x


def init_rnn_params(input_size=3, hidden_size=4):
    """
    练习 1:
    初始化 RNN 需要的参数。

    会用到:
    - torch.randn(a, b): 创建形状为 (a, b) 的随机张量
    - torch.zeros(n): 创建长度为 n 的全 0 张量

    你需要创建:
    - W_x: shape = (input_size, hidden_size)
    - W_h: shape = (hidden_size, hidden_size)
    - b: shape = (hidden_size,)

    为什么这样设计:
    - x_t.shape = (input_size,)
    - x_t @ W_x -> (hidden_size,)
    - h_prev.shape = (hidden_size,)
    - h_prev @ W_h -> (hidden_size,)
    """
    # TODO
    W_x = torch.randn(input_size,hidden_size)
    W_h = torch.randn(hidden_size,hidden_size)
    b = torch.randn(hidden_size)
    return W_x, W_h, b


def rnn_step(x_t, h_prev, W_x, W_h, b):
    """
    练习 2:
    写出 RNN 的单步计算。

    公式:
    h_t = tanh(x_t @ W_x + h_prev @ W_h + b)

    会用到:
    - `@`: 矩阵乘法
    - `torch.tanh(...)`: tanh 激活函数

    输入:
    - x_t: 当前时间步输入，shape = (input_size,)
    - h_prev: 上一步隐藏状态，shape = (hidden_size,)

    输出:
    - h_t: 当前隐藏状态，shape = (hidden_size,)
    """
    # TODO
    h_t = torch.tanh(x_t @ W_x + h_prev @ W_h +b)
    return h_t


def run_rnn_over_sequence(x, W_x, W_h, b):
    """
    练习 3:
    让 RNN 从第 1 个时间步跑到最后一个时间步。

    步骤:
    1. 创建初始隐藏状态 h
    2. 遍历每个时间步 x_t
    3. 每一步都调用 rnn_step
    4. 把每一步的 h 保存到 history

    会用到:
    - torch.zeros(...)
    - for 循环
    - list.append(...)
    - torch.stack(...)

    提示:
    - hidden_size 可以从 b.shape[0] 得到
    """
    # TODO
    history = []
    hiiden_size = b.shape[0]
    h = torch.zeros(hiiden_size)
    for x_t in x:
        h = rnn_step(x_t, h, W_x, W_h, b)
        history.append(h)
    history = torch.stack(history)
    return history


def main():
    x = make_one_sequence()
    print("x.shape =", x.shape)

    W_x, W_h, b = init_rnn_params(input_size=3, hidden_size=4)
    print("W_x.shape =", W_x.shape)
    print("W_h.shape =", W_h.shape)
    print("b.shape =", b.shape)

    history = run_rnn_over_sequence(x, W_x, W_h, b)
    print("history.shape =", history.shape)
    print("最后一个隐藏状态 =", history[-1])


if __name__ == "__main__":
    main()
