"""
第一课: 面向深度学习的 NumPy 入门

这份文件不是“背语法”的材料，而是给后面深度学习、机器学习、EEG 做准备的。
你只需要先把下面的 TODO 补上，理解这些操作在干什么就够了。

建议顺序:
1. 先看上半部分的例子
2. 再填空
3. 最后运行文件，看看输出是不是和注释里说的一样
"""

import numpy as np


def show_basic_numpy():
    """先看最核心的几个概念: 数组、形状、维度。"""
    x = np.array([1, 2, 3, 4])
    y = np.array([[1, 2], [3, 4]])

    print("x =", x)
    print("x.shape =", x.shape)
    print("y =\n", y)
    print("y.shape =", y.shape)
    print("y.ndim =", y.ndim)


def make_vector():
    """
    练习 1:
    创建一个一维数组，内容是 [10, 20, 30, 40]

    在深度学习里，这种一维数组常常表示:
    - 一个特征向量
    - 一条样本
    - 某个统计量序列
    """
    # TODO: 把下面的 None 改成正确代码
    vec = np.array([10,20,30,40])
    return vec


def make_matrix():
    """
    练习 2:
    创建一个 2x3 的二维数组，内容如下:
    [[1, 2, 3],
     [4, 5, 6]]

    在深度学习里，这常常表示:
    - 一个小批次里的数据
    - 一张表
    - 一个简单的特征矩阵
    """
    # TODO
    mat = np.array([[1,2,3],[4,5,6]])
    return mat


def get_element(mat):
    """
    练习 3:
    从二维数组 mat 中取出第二行第一列的元素。

    Python 的索引从 0 开始:
    - 第二行 -> index = 1
    - 第一列 -> index = 0
    """
    # TODO
    value = mat[1,0]
    return value


def reshape_to_batches(x, batch_size):
    """
    练习 4:
    把一维数组 x 变成若干个 batch。

    例如:
    x = np.array([1,2,3,4,5,6])
    batch_size = 2
    结果应该是:
    [[1, 2],
     [3, 4],
     [5, 6]]

    这就是深度学习里非常常见的“批量处理”思想。

    会用到的函数:
    - `reshape(...)`: 改变数组形状
    - `-1`: 让 NumPy 自动推断这一维长度
    """
    # TODO
    out = x.reshape(-1,batch_size)
    return out


def normalize(x):
    """
    练习 5:
    做一个最简单的归一化:
    (x - x.min()) / (x.max() - x.min())

    这个操作在信号处理、特征预处理、神经网络输入准备里都很常见。

    会用到的函数:
    - `x.min()`: 最小值
    - `x.max()`: 最大值
    """
    # TODO
    out = (x - x.min()) / (x.max() - x.min())
    return out


def add_bias(x, bias):
    """
    练习 6:
    利用广播机制，把 bias 加到 x 上。

    例如:
    x = [[1, 2, 3],
         [4, 5, 6]]
    bias = [10, 20, 30]

    输出应该是:
    [[11, 22, 33],
     [14, 25, 36]]

    这就是广播: 一维向量自动“扩展”到每一行。

    会用到的知识:
    - NumPy 广播机制
    - 直接写 `x + bias` 就可以
    """
    # TODO
    out = x + bias
    return out


def one_hot(label, num_classes):
    """
    练习 7:
    把类别标签转成 one-hot 向量。

    例如:
    label = 2, num_classes = 5
    结果: [0, 0, 1, 0, 0]

    这在分类任务里非常常见。

    会用到的函数:
    - `np.zeros(num_classes)`: 创建全 0 向量
    - `out[label] = 1`: 把正确位置设成 1
    """
    # TODO
    out = np.zeros(num_classes)
    out[label] = 1
    return out


def main():
    print("=== 例子: 先认识 NumPy ===")
    show_basic_numpy()

    print("\n=== 练习结果 ===")
    vec = make_vector()
    print("vector =", vec)

    mat = make_matrix()
    print("matrix =\n", mat)

    if mat is not None:
        print("mat.shape =", mat.shape)
        print("second row, first col =", get_element(mat))

    x = np.array([1, 2, 3, 4, 5, 6])
    print("reshape_to_batches(x, 2) =\n", reshape_to_batches(x, 2))

    sig = np.array([10.0, 20.0, 30.0, 50.0])
    print("normalize(sig) =", normalize(sig))

    feat = np.array([[1, 2, 3], [4, 5, 6]])
    bias = np.array([10, 20, 30])
    print("add_bias(feat, bias) =\n", add_bias(feat, bias))

    print("one_hot(2, 5) =", one_hot(2, 5))


if __name__ == "__main__":
    main()
