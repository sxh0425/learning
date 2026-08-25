"""
第四课: 读表格练习

这课只练一件事:
把不同路径下的 CSV 读进来。

你先熟悉:
1. 绝对路径 / 相对路径
2. 带空格的路径
3. 读完后看 `shape`、`head()`、`columns`
"""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]


def read_table(path):
    """
    练习 1:
    读入一个 CSV 文件。

    会用到的函数:
    - `pd.read_csv(path)`: 读 CSV
    """
    # TODO
    df = pd.read_csv(path)
    return df


def show_table_info(df):
    """
    练习 2:
    打印表的基本信息。

    会用到的函数:
    - `df.shape`
    - `df.columns`
    - `df.head()`
    """
    # TODO
    info = {
        "shape": df.shape,
        "columns": list(df.columns),
        "head": df.head(),
    }
    return info


def load_all_tables():
    """
    练习 3:
    把下面这些文件都读出来。

    文件路径:
    - `data/tables/eeg_sessions.csv`
    - `data/tables/raw/session_01.csv`
    - `data/tables/raw/session_02.csv`
    - `data/tables/labels/subject_labels.csv`
    - `data/tables/reports/quality report.csv`
    """
    paths = [
        BASE_DIR / "data" / "tables" / "eeg_sessions.csv",
        BASE_DIR / "data" / "tables" / "raw" / "session_01.csv",
        BASE_DIR / "data" / "tables" / "raw" / "session_02.csv",
        BASE_DIR / "data" / "tables" / "labels" / "subject_labels.csv",
        BASE_DIR / "data" / "tables" / "reports" / "quality report.csv",
    ]

    tables = []
    for path in paths:
        tables.append(read_table(path))
    return tables


def main():
    tables = load_all_tables()
    for i, df in enumerate(tables, start=1):
        print(f"\n=== 表 {i} ===")
        print(show_table_info(df))


if __name__ == "__main__":
    main()
