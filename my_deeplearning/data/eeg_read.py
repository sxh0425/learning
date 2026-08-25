from pathlib import Path
import mne
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
path = root / 'datasets' / 'MCI_or_HC' / '1.edf'

raw = mne.io.read_raw_edf(path, preload=True)


print("----------------------------------------")
print(raw.ch_names) # Print the channel names

print("----------------------------------------")
print(len(raw.ch_names)) # Print the number of channels

print("----------------------------------------")
print(raw.info) # Print the raw data info 其实只要运行这个就可以得到绝大多数的信息

print("----------------------------------------")
print(raw.info['sfreq']) # Print the sampling frequency

print("----------------------------------------")
print(raw.info['nchan']) # Print the number of channels

print("----------------------------------------")
print(raw.info['ch_names']) # Print the channel names again

print("----------------------------------------")
print(raw.n_times) # Print the number of time points

print("----------------------------------------")
print(raw.n_times / raw.info['sfreq']) # Print the duration of the recording in seconds 读取总时长的！！

print("----------------------------------------")

data = raw.get_data() # Get the data as a NumPy array
print(data.shape) # Print the shape of the data array (通道数，时间点数)，注意不是秒数，而是上面这个n_times
print(type(data)) # Print the data array
