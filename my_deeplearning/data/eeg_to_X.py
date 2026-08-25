"""把 EDF 脑电文件处理成深度学习需要的 X。

这个文件先只做一件事：
EDF 文件 -> 切成很多窗口 -> X

最终目标:
- X.shape = (窗口数量, 通道数, 每个窗口的采样点数)

先不要急着做滤波、去伪迹、复杂特征。
我们先把最基本的数据形状跑通。
"""
from pathlib import Path
import mne
import numpy as np
from tqdm import tqdm
import pandas as pd

def read_one_edf(edf_path):
    """读取一个 EDF 文件。

    你要完成:
    - 用 mne 读取 EDF
    - 用 get_data() 得到 numpy 数组

    返回:
    - data.shape = (通道数, 总采样点数)
    - sfreq = 采样率
    """
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
    data = raw.get_data()
    sfreq = raw.info["sfreq"]

    return data, sfreq


def cut_windows(data, sfreq, window_sec, stride_sec):
    """把一个长 EEG 切成很多小窗口。

    输入:
    - data.shape = (通道数, 总采样点数)
    - sfreq = 采样率
    - window_sec = 每个窗口多少秒
    - stride_sec = 每次移动多少秒

    输出:
    - X_one_file.shape = (窗口数量, 通道数, 每个窗口的采样点数)
    """
    window_size = int(sfreq * window_sec)
    stride_size = int(sfreq * stride_sec)

    windows = []

    starts = range(0, data.shape[1] - window_size + 1, stride_size)

    for start in tqdm(starts, desc="切窗口", leave=False):
        end = start + window_size
        window = data[:, start : end] #这个data的类别是numpy.ndarray，shape是(通道数，总采样点数)，所以切片后window的shape是(通道数，窗口采样点数)
        windows.append(window) #所以这里是将多个数组append进列表内

    X_one_file = np.stack(windows) #把列表的这一维度升成numpy的一维，一般来说升0维

    return X_one_file


def build_X_from_edf_files(edf_paths, window_sec, stride_sec):
    """读取多个 EDF 文件，并合成最终的 X。

    输入:
    - edf_paths: 多个 EDF 文件路径

    输出:
    - X.shape = (总窗口数量, 通道数, 每个窗口的采样点数)

    练习:
    你需要在这个函数里完成“多个 EDF -> 一个总 X”。
    会用到:
    - read_one_edf(edf_path)
    - cut_windows(data, sfreq, window_sec, stride_sec)
    - all_X.append(X_one_file)
    - np.concatenate(all_X, axis=0)
    """
    all_X = []

    for edf_path in edf_paths:
        # 在这里补全这个 EDF 的读取、切窗、保存。
        data, sfreq = read_one_edf(edf_path)
        X_one_file = cut_windows(data, sfreq, window_sec, stride_sec) #X_one_file.shape = (窗口数量, 通道数, 每个窗口的采样点数)是一个数组
        all_X.append(X_one_file)

    # 在这里把 all_X 合成最终的 X。
    X = np.concatenate(all_X, axis=0) #已经是三维的了，不能再增加一个维度了
    # 对于一般的 EEG 数据，X.shape = (总窗口数量, 通道数, 每个窗口的采样点数)
    return X


def build_y_for_one_edf(edf_path, X_one_file, file_labels):
    """给一个 EDF 切出来的所有窗口配标签。

    输入:
    - edf_path: 当前 EDF 文件路径，比如 1.edf
    - X_one_file.shape = (窗口数量, 通道数, 每个窗口的采样点数)
    - file_labels: 每个 EDF 文件对应的标签列表

    输出:
    - y_one_file.shape = (窗口数量,) 
    """
    file_number = int(edf_path.stem)
    label = file_labels[file_number - 1]
    y_one_file = np.full(len(X_one_file), label)

    return y_one_file


def build_X_y_from_edf_files(edf_paths, file_labels, window_sec, stride_sec):
    """读取多个 EDF 文件，并同时生成配对好的 X 和 y。

    这个函数会调用前面的 build_X_from_edf_files。
    它自己只多做一件事:
    - 给每个 EDF 切出来的窗口配标签

    最终输出:
    - X.shape = (总窗口数量, 通道数, 每个窗口的采样点数)
    - y.shape = (总窗口数量,)
    """
    all_X = []
    all_y = []

    for edf_path in tqdm(edf_paths, desc="生成配对好的 X 和 y", leave=False):
        X_one_file = build_X_from_edf_files([edf_path], window_sec, stride_sec)
        y_one_file = build_y_for_one_edf(edf_path, X_one_file, file_labels)

        all_X.append(X_one_file)
        all_y.append(y_one_file)

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    return X, y
