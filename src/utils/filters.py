"""
This module contains functions to read data from different file formats.
"""


import os,torch
import logging
import numpy as np
import pandas as pd
from colorednoise import powerlaw_psd_gaussian
from scipy.signal import butter, filtfilt, iirnotch
import math

def set_gpu(gpu_no='0'):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_no    # or 0,1,2,3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"use gpu: {gpu_no}, total:{torch.cuda.device_count()}")
    return device



# # 配置日志记录
# logging.basicConfig(
#     level=logging.DEBUG,  # 设置日志级别
#     # format='%(asctime)s - %(levelname)s - %(message)s',  # 设置输出格式
#     format='%(message)s',  # 设置输出格式
#     handlers=[logging.StreamHandler()]  # 设置输出到控制台
#     # handlers=[logging.NullHandler()]  # 不输出
# )

# 4阶的巴特沃斯滤波器，20-500Hz带通滤波
def butter_bandpass_filter_2d(data, lowcut=20, highcut=500, fs=2000, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    if high >= 1:
        high = 1.0-1e-6
        print(f'oversampling and data distortion, highcut: {fs/2}')
    b, a = butter(order, [low, high], btype='band')
    # 对每一列进行滤波
    filtered_data = np.zeros_like(data)
    for i in range(data.shape[1]):
        filtered_data[:, i] = filtfilt(b, a, data[:, i])
    return filtered_data
# 定义50 Hz 陷波滤波器函数
def notch_filter(data, cutoff=50.0, Q=30.0, fs=2000):
    b, a = iirnotch(cutoff, Q, fs)
    # 对每一列进行滤波
    filtered_data = np.zeros_like(data)
    for i in range(data.shape[1]):
        filtered_data[:, i] = filtfilt(b, a, data[:, i])
    return filtered_data
# 低通滤波
def lowpass_filter(data, cutoff=1, fs=100, order=5.0):
    """
    Hampel 滤波器, 去除离群值
    低通滤波器函数，使用巴特沃斯滤波器  
    """
    # # 两次 Hampel 滤波
    # data_filtered = apply_hampel_filter_to_tau_data(
    #     data, 
    #     window_size=200,  # 窗口大小，对应原来的kernel_size
    #     threshold=0.5,  # 离群值检测阈值，可以调整
    # )
    # data_filtered = apply_hampel_filter_to_tau_data(
    #     data_filtered, 
    #     window_size=100,  # 窗口大小，对应原来的kernel_size
    #     threshold=0.1,  # 离群值检测阈值，可以调整
    # )
    # data = data_filtered
    # 低通滤波
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    filtered_data = np.zeros_like(data)
    for i in range(data.shape[1]):
        filtered_data[:, i] = filtfilt(b, a, data[:, i])
    return filtered_data
# 创建噪声
def creat_noise(scale, size, type='white'):
    if type == 'white':
        noise = np.random.normal(loc=0, scale=scale, size=size)
    elif type == 'pink':
        noise = powerlaw_psd_gaussian(1, size)*scale
    elif type == 'brown':
        noise = powerlaw_psd_gaussian(2, size)*scale
    return noise
# 添加噪声
def add_noise(data,noise_rate=0.3,type='white'):
    data = data * 1e3
    data_n = np.zeros_like(data)
    for i in range(data.shape[1]):
        # noise = np.random.normal(loc=0, scale=noise_rate*data[:,i].std(), size=data[:,i].shape)
        noise = creat_noise(noise_rate*data[:,i].std(), data[:,i].shape, type)
        noise = notch_filter(butter_bandpass_filter_2d(noise.reshape(-1,1)))[:,0]
        data_n[:,i] = (data[:,i] + noise) * 1e-3
    return data_n
# 截取滤波采样
def IFS(data, st_tm=380, ed_tm=440, fs=2000, factor=20):
    logging.info(f'raw data size: {data.shape[0]//fs}s, intercept {st_tm}s-{ed_tm}s')
    data_f = data[math.floor(st_tm*fs):math.floor(ed_tm*fs)]
    original_data = notch_filter(butter_bandpass_filter_2d(data_f))
    original_data = abs(original_data)
    downsampled_data = original_data.reshape(-1, factor, original_data.shape[1]).mean(axis=1)
    # downsampled_data = np.median(original_data.reshape(-1, factor, original_data.shape[1]),axis=1)  # 中位数滤波
    return downsampled_data
# 截取采样
def IS(data, st_tm=380, ed_tm=440, fs=100, factor=1):
    logging.info(f'raw data size: {data.shape[0]//fs}s, intercept {st_tm}s-{ed_tm}s')
    original_data = data[math.floor(st_tm*fs):math.floor(ed_tm*fs)]
    # downsampled_data = original_data.reshape(-1, factor, original_data.shape[1]).mean(axis=1)   # 均值采样
    # downsampled_data = np.median(original_data.reshape(-1, factor, original_data.shape[1]),axis=1)    # 中位数采样
    downsampled_data = original_data.reshape(-1, factor, original_data.shape[1])[:, 0, :]   # 直接采样

    return downsampled_data
# 均值滤波
def mean_filter(data, window_size=10):
    # 使用pad来处理边界
    padded_data = np.pad(data, ((window_size // 2, window_size // 2), (0, 0)), mode='edge')
    filtered_data = np.zeros_like(data)
    for i in range(data.shape[1]):  # 对每个通道进行处理
        for j in range(data.shape[0]):
            filtered_data[j, i] = np.mean(padded_data[j:j + window_size, i])
    return filtered_data
# 3 sigma 滤波
def filter_outliers(data, window_size=100, sigma=3):
    data_series = pd.Series(data.flatten())
    rolling_mean = data_series.rolling(window=window_size, center=True).mean()
    rolling_std = data_series.rolling(window=window_size, center=True).std()
    upper_bound = rolling_mean + sigma * rolling_std
    lower_bound = rolling_mean - sigma * rolling_std
    filtered_data = data_series.where((data_series <= upper_bound) & (data_series >= lower_bound), np.nan)
    filtered_data = filtered_data.interpolate(method='linear').bfill().ffill()
    return filtered_data.values.reshape(-1, 1)




from scipy.signal import resample_poly
import numpy as np

def resample_data_poly(data, original_fs, target_fs):
    """
    使用多相滤波器进行高质量重采样
    
    Parameters:
    -----------
    data : np.ndarray
        输入数据，形状为 (n_samples, n_channels)
    original_fs : float
        原始采样率
    target_fs : float
        目标采样率
        
    Returns:
    --------
    np.ndarray
        重采样后的数据
    """
    if original_fs == target_fs:
        return data
    
    # 计算上采样和下采样因子
    from fractions import Fraction
    ratio = Fraction(int(target_fs), int(original_fs))
    up = ratio.numerator
    down = ratio.denominator
    
    # 对每个通道进行重采样并收集结果
    resampled_channels = []
    for i in range(data.shape[1]):
        resampled_channel = resample_poly(data[:, i], up, down)
        resampled_channels.append(resampled_channel)
    
    # 将所有通道堆叠成最终的数组
    resampled_data = np.column_stack(resampled_channels)
    
    return resampled_data





































# Hampel滤波器
# Hampel滤波器是一种基于中位数的离群值检测和替换方法，适用于一维和二维数据
from scipy.signal import medfilt
import numpy as np

def hampel_filter(data, window_size=5, threshold=3.0):
    """
    应用Hampel滤波器来检测和替换离群值
    
    Parameters:
    -----------
    data : numpy.ndarray
        输入数据，形状为 (n_samples, n_channels) 或 (n_samples,)
    window_size : int, optional
        滑动窗口大小，必须为奇数，默认为5
    threshold : float, optional
        离群值检测的阈值倍数，默认为3.0
        
    Returns:
    --------
    numpy.ndarray
        滤波后的数据，与输入数据形状相同
    """
    if not isinstance(data, np.ndarray):
        raise ValueError("Input data must be a NumPy array")
    
    # 确保窗口大小为奇数
    if window_size % 2 == 0:
        window_size += 1
        print(f"Warning: window_size adjusted to {window_size} (must be odd)")
    
    # 处理一维数据
    if data.ndim == 1:
        return _hampel_filter_1d(data, window_size, threshold)
    
    # 处理多维数据
    elif data.ndim == 2:
        filtered_data = np.zeros_like(data)
        for i in range(data.shape[1]):
            filtered_data[:, i] = _hampel_filter_1d(data[:, i], window_size, threshold)
        return filtered_data
    
    else:
        raise ValueError("Input data must be 1D or 2D array")

def _hampel_filter_1d(signal, window_size, threshold):
    """
    对一维信号应用Hampel滤波器
    
    Parameters:
    -----------
    signal : numpy.ndarray
        一维输入信号
    window_size : int
        滑动窗口大小
    threshold : float
        离群值检测阈值
        
    Returns:
    --------
    numpy.ndarray
        滤波后的一维信号
    """
    n = len(signal)
    filtered_signal = signal.copy()
    half_window = window_size // 2
    
    # 计算修正的z-score用于离群值检测
    for i in range(n):
        # 确定窗口边界
        start_idx = max(0, i - half_window)
        end_idx = min(n, i + half_window + 1)
        
        # 提取窗口内的数据
        window_data = signal[start_idx:end_idx]
        
        # 计算中位数和中位数绝对偏差(MAD)
        median = np.median(window_data)
        mad = np.median(np.abs(window_data - median))
        
        # 避免除以零
        if mad == 0:
            mad = np.finfo(float).eps
        
        # 计算修正的z-score
        modified_z_score = 0.6745 * (signal[i] - median) / mad
        
        # 如果是离群值，用中位数替换
        if np.abs(modified_z_score) > threshold:
            filtered_signal[i] = median
    
    return filtered_signal

def apply_hampel_filter_to_tau_data(tau_data, window_size=5, threshold=3.0, plot_comparison=False):
    """
    对tau_data应用Hampel滤波器的便捷函数
    
    Parameters:
    -----------
    tau_data : numpy.ndarray
        输入的tau数据
    window_size : int, optional
        Hampel滤波器的窗口大小，默认为5
    threshold : float, optional
        离群值检测阈值，默认为3.0
    plot_comparison : bool, optional
        是否绘制滤波前后的对比图，默认为False
        
    Returns:
    --------
    numpy.ndarray
        滤波后的tau数据
    """
    if not isinstance(tau_data, np.ndarray):
        print("Warning: tau_data is not a NumPy array, Hampel filter not applied.")
        return tau_data
    
    print(f"Applying Hampel filter with window_size={window_size}, threshold={threshold}")
    
    # 应用Hampel滤波器
    tau_data_filtered = hampel_filter(tau_data, window_size=window_size, threshold=threshold)
    
    # 计算滤波统计信息
    if tau_data.ndim == 2:
        outliers_detected = 0
        for i in range(tau_data.shape[1]):
            outliers_detected += np.sum(tau_data[:, i] != tau_data_filtered[:, i])
        print(f"Total outliers detected and corrected: {outliers_detected}")
    else:
        outliers_detected = np.sum(tau_data != tau_data_filtered)
        print(f"Outliers detected and corrected: {outliers_detected}")

    
    return tau_data_filtered