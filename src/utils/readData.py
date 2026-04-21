"""
This module provides utility functions for reading data from various file formats:
- get_emg_data: Reads EMG data from Biopac (.acq) files.
- get_opensim_data: Reads kinematic/kinetic data from OpenSim (.mot/.sto) files.
- get_mat_data: Reads angle data from MATLAB (.mat) files.
"""
import bioread
import numpy as np
import pandas as pd
import scipy
import os

# 读取 biopac 数据
def get_emg_data(file_path):
    # 获取文件扩展名
    file_extension = os.path.splitext(file_path)[1].lower()

    if file_extension == '.mat':
        # 如果是.mat文件，调用get_mat_data方法
        return get_mat_data(file_path)
    else:
        # 如果是其他格式的文件，使用bioread读取
        data = bioread.read_file(file_path)
        semg_data = []
        for channel in data.channels:
            semg_data.append(channel.data)
        emg_data = np.array(semg_data).T
        return emg_data

# 读取 OpenSim 数据
def get_opensim_data(file_path,side='right'):
    # 获取文件扩展名
    file_extension = os.path.splitext(file_path)[1].lower()
    
    if file_extension == '.mat':
        # 如果是.mat文件，调用get_mat_data方法
        return get_mat_data(file_path)
    else:
        # 如果是其他格式的文件，使用pandas读取
            
        with open(file_path, 'r') as file:
            lines = file.readlines()
        # Find the line where the header ends
        endheader_index = lines.index('endheader\n')
        # Extract the column names from the line after 'endheader'
        columns = lines[endheader_index + 1].strip().split()
        # Read the data into a DataFrame
        # data = pd.read_csv(filepath, delim_whitespace=True, skiprows=endheader_index + 2, names=columns)
        data = pd.read_csv(file_path, sep='\\s+', skiprows=endheader_index + 2, names=columns)
        if side == 'left':
            try:
                return data[['arm_flex_l_moment', 'arm_add_l_moment','arm_rot_l_moment','elbow_flex_l_moment']].to_numpy()
            except:
                return data[['arm_flex_l', 'arm_add_l','arm_rot_l','elbow_flex_l']].to_numpy()
        elif side == 'right':  # 默认是右侧数据
            try:
                return data[['arm_flex_r_moment', 'arm_add_r_moment','arm_rot_r_moment','elbow_flex_r_moment']].to_numpy()
            except:
                return data[['arm_flex_r', 'arm_add_r','arm_rot_r','elbow_flex_r']].to_numpy()
        
# 读取 .mat 数据
def get_mat_data(file_path):
    # mat_data = scipy.io.loadmat(file_path)
    # print(f'keys: {mat_data.keys()}')
    # array_name = file_path.split('\\')[-1].split('.')[0] if len(mat_data.keys()) == 4 else 'data'
    # # ang_list = [1,2,4,6,7]
    # ang_data = mat_data[array_name]

    mat_data = scipy.io.loadmat(file_path)
    data_keys = [key for key in mat_data.keys() if not key.startswith('__')]

    largest_key = None
    largest_size = 0
    largest_data = None

    for key in data_keys:
        data = mat_data[key]
        if hasattr(data, 'shape'):
            size = data.size  # 总元素个数
            # print(f"键 '{key}': 形状={data.shape}, 尺寸={size}, 类型={data.dtype}")
            
            # 更新最大矩阵
            if size > largest_size:
                largest_size = size
                largest_key = key
                largest_data = data
        # else:
            # print(f"键 '{key}': 非数组类型={type(data)}")
    return largest_data