import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parents[1]
file_path = root / 'datasets' / 'MCI_or_HC' / 'states.xlsx'

def read_excel_file(file_path):
    """
    Reads an Excel file and returns a DataFrame.

    Parameters:
    file_path (str): The path to the Excel file.

    Returns:
    pd.DataFrame: A DataFrame containing the data from the Excel file.
    """
    try:
        df = pd.read_excel(file_path)
        return df
    except Exception as e:
        print(f"Error reading the Excel file: {e}")
        return None

def build_y_from_excel(file_path, label_column, label_map):
    """从表格里读取标签，并转换成数字。

    参数:
    - file_path: 表格路径
    - label_column: 标签列名，比如 "status"
    - label_map: 标签映射，比如 {"NORMAL": 0, "MCI": 1}
    """
    df = read_excel_file(file_path)
    y = df[label_column].tolist()
    for i in range(len(y)):
        y[i] = label_map[y[i]]

    return y


