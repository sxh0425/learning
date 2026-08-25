"""
第三课: Pandas 最小够用版

这一课只学和深度学习、实验数据处理最常见的部分:
1. 读 CSV
2. 看 DataFrame / Series
3. 取列、筛行
4. 处理缺失值

你不用把 Pandas 学深，先会用它看数据就够了。
"""

import pandas as pd


def build_fake_table():
    """
    构造一张小表，模拟 EEG 实验记录。

    每一行可以理解成一个样本或一次记录。
    """
    data = {
        "subject": [1, 1, 2, 2],
        "trial": [1, 2, 1, 2],
        "label": [0, 1, 0, 1],
        "score": [0.82, 0.91, None, 0.76],
    }
    return pd.DataFrame(data)


def load_csv(path):
    """
    练习 1:
    从 CSV 文件读取表格。

    会用到的函数:
    - `pd.read_csv(path)`: 读取 CSV 文件，返回 DataFrame
    """
    # TODO
    df = None
    return df


def get_label_column(df):
    """
    练习 2:
    取出 label 这一列。

    会用到的函数:
    - `df["label"]`: 按列名取一列，返回 Series
    """
    # TODO
    out = df["label"]
    return out


def select_two_columns(df):
    """
    练习 3:
    只保留 subject 和 label 两列。

    会用到的函数:
    - `df[["col1", "col2"]]`: 选择多列
    """
    # TODO
    out = df[["subject","label"]]
    return out


def filter_positive_labels(df):
    """
    练习 4:
    只保留 label == 1 的行。

    会用到的函数:
    - `df["label"] == 1`: 得到布尔条件
    - `df[condition]`: 按条件筛行
    """
    # TODO
    out = df[df["label"] == 1]
    return out


def fill_missing_score(df):
    """
    练习 5:
    把 score 列里的缺失值补成 0。

    会用到的函数:
    - `df["score"].fillna(0)`: 把缺失值填成 0
    """
    # TODO
    out = df["score"].fillna(0)
    return out


def describe_score(df):
    """
    练习 6:
    看一下 score 列的简单统计信息。

    会用到的函数:
    - `df["score"].describe()`: 查看统计摘要
    """
    # TODO
    out = df["score"].describe()
    return out


def main():
    df = build_fake_table()
    print("原始表格:")
    print(df)

    print("\nlabel 列:")
    print(get_label_column(df))

    print("\n只保留两列:")
    print(select_two_columns(df))

    print("\n筛选 label==1 的行:")
    print(filter_positive_labels(df))

    print("\n填充缺失值:")
    print(fill_missing_score(df))

    print("\nscore 统计:")
    print(describe_score(df))


if __name__ == "__main__":
    main()
