import torch
import numpy as np
from collections import deque
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
from colorednoise import powerlaw_psd_gaussian
import logging

from .filters import butter_bandpass_filter_2d,notch_filter


class MakeDataset:
    def __init__(self, emg_data, tau_data, device, batch_size=512, ratio=0.5,
                 mem_his_num=20, skip_num=1, per_days=None, noise_rate=None,
                 noise_type='white'):
        """
        初始化 MakeDataset 类。

        Args:
            emg_data (np.ndarray): EMG 信号数据。
            tau_data (np.ndarray): 关节角度数据。
            device (torch.device): 计算设备 (例如: 'cpu' 或 'cuda').
            batch_size (int, optional): DataLoader 的批大小. Defaults to 512.
            ratio (float, optional): 训练集/总数据集的比例. Defaults to 0.5.
            mem_his_num (int, optional): 滑动窗口的时间步长. Defaults to 20.
            skip_num (int, optional): 滑动窗口的步长. Defaults to 1.
            per_days (int, optional): 从训练集和测试集中去除的天数 (如果需要). Defaults to None.
            noise_rate (float, optional): 添加到测试集的噪声比例. Defaults to None.
            noise_type (str, optional): 噪声类型 ('white' 等). Defaults to 'white'.
        """
        self.emg_data = emg_data
        self.tau_data = tau_data
        self.device = device
        self.batch_size = batch_size
        self.ratio = ratio
        self.mem_his_num = mem_his_num
        self.skip_num = skip_num
        self.per_days = per_days
        self.noise_rate = noise_rate
        self.noise_type = noise_type
        self.factor = self.emg_data.shape[0] // self.tau_data.shape[0]
        self.x_train, self.x_test, self.y_train, self.y_test = self._split_data()
        if self.noise_rate and self.noise_rate > 0:
            self.x_test = self._add_noise(self.x_test, self.noise_rate, type=self.noise_type)
        self.x_scaler_list = None
        self.X_train_tensor, self.y_train_tensor, self.X_test_tensor, self.y_test_tensor = self._preprocess_and_create_tensors()
        self.train_loader, self.test_loader = self._create_dataloaders()
        self._log_data_info()
        # 绑定数据集属性
        self.batch, self.length = self.batch_size, self.X_train_tensor.shape[1]
        self.in_dim, self.out_dim = self.X_train_tensor.shape[2], self.y_train_tensor.shape[1]
        self.per_days = self.per_days if self.per_days else 0
        self.skip_num = self.skip_num if self.skip_num else 1
        self.mem_his_num = self.mem_his_num if self.mem_his_num else 20
        self.factor = self.factor if self.factor else 1
        self.noise_rate = self.noise_rate if self.noise_rate else 0

    def _log_data_info(self):
        logging.info("original data: ")
        logging.info(f'emg data:\t{self.emg_data.shape},\temg_mean:{self.emg_data.mean():.3e},\temg_std:{self.emg_data.std():.3e}')
        logging.info(f'motion data:\t{self.tau_data.shape},\ttau_mean:{self.tau_data.mean():.3e},\ttau_std:{self.tau_data.std():.3e}')
        if self.noise_rate and self.noise_rate > 0:
            logging.info("noise data: ")
            logging.info(f'emg data:\t{self.x_test.shape},\ttest_emg_std:{self.x_test.std():.3e}')
        logging.info(f'tensor shape:')
        logging.info(f'x train shape: {self.X_train_tensor.shape}')
        logging.info(f'y train shape: {self.y_train_tensor.shape}')
        logging.info(f'x test shape: {self.X_test_tensor.shape}')
        logging.info(f'y test shape: {self.y_test_tensor.shape}')

    def _split_data(self):
        """划分训练集和测试集。"""
        train_test_division_x = round(self.ratio * self.emg_data.shape[0])
        train_test_division_y = round(self.ratio * self.tau_data.shape[0])
        x_train, x_test = self.emg_data[:train_test_division_x], self.emg_data[train_test_division_x:]
        y_train, y_test = self.tau_data[:train_test_division_y], self.tau_data[train_test_division_y:]
        return x_train, x_test, y_train, y_test

    def creat_noise(self, scale, size, type='white'):
        """创建指定类型的噪声。"""
        if type == 'white':
            noise = np.random.normal(loc=0, scale=scale, size=size)
        elif type == 'pink':
            noise = powerlaw_psd_gaussian(1, size) * scale
        elif type == 'brown':
            noise = powerlaw_psd_gaussian(2, size) * scale
        return noise

    def _add_noise(self, data, noise_rate=0.3, type='white'):
        """向数据添加指定类型的噪声，并进行带阻和陷波滤波。"""
        data_n = np.zeros_like(data, dtype=np.float32)
        fs = self.factor*100  # 计算 EMG 采样率
        for i in range(data.shape[1]):
            noise = self.creat_noise(noise_rate * data[:, i].std(), data[:, i].shape, type)
            # 应用带阻滤波器 (58-62 Hz)
            noise_bandstop = butter_bandpass_filter_2d(noise.reshape(-1, 1), fs=fs)[:, 0]
            # 应用陷波滤波器 (60 Hz)
            noise_notched = notch_filter(noise_bandstop.reshape(-1, 1), fs=fs)[:, 0]
            data_n[:, i] = data[:, i] + noise_notched
        return data_n

    def _standardize(self, data):
        """标准化数据到 [0, 1] 范围。"""
        data_scaled, scaler_list = np.empty_like(data), []
        for i in range(data.shape[1]):
            scaler = MinMaxScaler()
            data_scaled[:, i] = scaler.fit_transform(data[:, i].reshape(-1, 1)).reshape(data[:, i].shape)
            scaler_list.append(scaler)
        return data_scaled, scaler_list

    def _transform(self, data, scaler_list):
        """使用已有的 scaler 转换数据。"""
        data_scaled = np.empty_like(data)
        for i in range(data.shape[1]):
            data_scaled[:, i] = scaler_list[i].transform(data[:, i].reshape(-1, 1)).reshape(data[:, i].shape)
        return data_scaled

    def _slidwindow(self, data, mem_his_num, skip_num):
        """应用滑动窗口。"""
        deq, data_list = deque(maxlen=mem_his_num), []
        for i in range(0, len(data) - mem_his_num + 1, skip_num):
            deq.clear()  # 清空队列
            for j in range(mem_his_num):
                deq.append(data[i + j])
            data_list.append(list(deq))
        return np.array(data_list)

    def _preprocess_and_create_tensors(self):
        """预处理数据并创建 PyTorch 张量。"""
        # 处理训练数据
        x_train_scaled, self.x_scaler_list = self._standardize(np.abs(self.x_train))
        x_train_deq = self._slidwindow(x_train_scaled, self.mem_his_num * self.factor, self.factor)
        x_train_array = x_train_deq
        y_train_array = np.array(self.y_train[self.mem_his_num - 1::self.skip_num])
        X_train_tensor = torch.tensor(x_train_array, dtype=torch.float32).to(self.device)
        y_train_tensor = torch.tensor(y_train_array, dtype=torch.float32).to(self.device)

        # 处理测试数据
        x_test_scaled = self._transform(np.abs(self.x_test), self.x_scaler_list)
        x_test_deq = self._slidwindow(x_test_scaled, self.mem_his_num * self.factor, self.factor)
        x_test_array = x_test_deq
        y_test_array = np.array(self.y_test[self.mem_his_num - 1::self.skip_num])
        X_test_tensor = torch.tensor(x_test_array, dtype=torch.float32).to(self.device)
        y_test_tensor = torch.tensor(y_test_array, dtype=torch.float32).to(self.device)

        if self.per_days:
            X_train_tensor = X_train_tensor[:-self.per_days]
            y_train_tensor = y_train_tensor[self.per_days:]
            X_test_tensor = X_test_tensor[:-self.per_days]
            y_test_tensor = y_test_tensor[self.per_days:]

        return X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor

    def _create_dataloaders(self):
        """创建训练集和测试集 DataLoader。"""
        train_dataset = TensorDataset(self.X_train_tensor, self.y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
        test_dataset = TensorDataset(self.X_test_tensor, self.y_test_tensor)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        return train_loader, test_loader



import os
from typing import List, Dict, Tuple, Union, Optional
from pathlib import Path
import torch
import logging
from torch.utils.data import TensorDataset, DataLoader, ConcatDataset

from .readData import get_emg_data, get_opensim_data
from .filters import IFS, IS, lowpass_filter, resample_data_poly


class MakeTimeDatasetMultiAction:
    """
    针对多种动作的时域数据加载器，用于研究动作间泛化问题
    可以根据不同的策略组织训练集和测试集
    """
    def __init__(self, 
                 data_files: List[str], 
                 device: torch.device,
                 batch_size: int = 512,
                 ratio: float = 0.5,
                 mem_his_num: int = 50,
                 skip_num: int = 1,
                 per_days: Optional[int] = None,
                 noise_rate: Optional[float] = None,
                 noise_type: str = 'white',
                 cross_validation_mode: str = 'leave_one_out',
                 target_action: Optional[int] = None,
                 cutoff: float = 1.5,
                 emg_factor: int = 2,
                 side: str = 'right'):
        """
        初始化多动作时域数据集
        
        Args:
            data_files: EMG和角度数据文件列表 [(emg_file1, tau_file1), (emg_file2, tau_file2),...]
            device: 计算设备
            batch_size: 批大小
            ratio: 如果使用经典训练模式，训练/测试集比例
            mem_his_num: 滑动窗口大小
            skip_num: 滑动窗口步长
            per_days: 从训练集和测试集去除的天数
            noise_rate: 添加到测试集的噪声比例
            noise_type: 噪声类型
            cross_validation_mode: 交叉验证模式，可选值:
                - 'leave_one_out': 留一法，将某一个动作作为测试集，其余作为训练集
                - 'leave_one_trial_out': 留一实验法，将每个动作的一次实验作为测试集
                - 'classic': 经典划分，每个动作按比例划分训练和测试数据
            target_action: 当使用'leave_one_out'模式时，指定作为测试集的动作索引
        """
        self.data_files = data_files
        self.device = device
        self.batch_size = batch_size
        self.ratio = ratio
        self.mem_his_num = mem_his_num
        self.skip_num = skip_num
        self.per_days = per_days
        self.noise_rate = noise_rate
        self.noise_type = noise_type
        self.cross_validation_mode = cross_validation_mode
        self.target_action = target_action
        self.cutoff = cutoff
        self.emg_factor = emg_factor
        self.side = side
        
        
        # 存储每个动作的数据集
        self.action_datasets = []
        
        # 加载所有数据
        self._load_all_data()
        
        # 根据选择的模式生成训练和测试集
        self.train_loader, self.test_loader = self._create_train_test_loaders()
        
        # 记录一些全局参数，用于模型构建
        self._set_global_params()
        
        # 日志记录
        self._log_data_info()

    def _load_all_data(self):
        """加载所有数据文件，处理EMG和关节角度数据"""
        logging.info(f"加载数据文件，共{len(self.data_files)}个动作...")
        
        for i, file_path in enumerate(self.data_files):
            file_name = os.path.basename(file_path)
            logging.info(f"处理动作 {i+1}/{len(self.data_files)}: {file_name}")  

            try:
                # 加载EMG和角度数据
                emg_file = file_path + '.acq'
                tau_file = file_path + '.sto'
                if not os.path.exists(tau_file):
                    emg_file = file_path + '_emg.mat'
                    tau_file = file_path + '_tau.mat'  # 力矩数据文件
                # target_line = [0,2,3]
                emg_data = get_emg_data(emg_file)
                tau_data = get_opensim_data(tau_file, side=self.side)  # 力矩数据

                # tau_data = resample_data_poly(tau_data, original_fs=90, target_fs=100)

                # 计算时间上限
                to_tm = min(emg_data.shape[0] // 2000, tau_data.shape[0] // 100)
                # ct_a_tm,ct_b_tm = 30,50
                ct_a_tm,ct_b_tm = 10,to_tm-10

                # # 确保时间范围一致
                # st_tm, ed_tm = 10, to_tm-10
                # if ed_tm <= st_tm:
                #     # 如果计算出的结束时间小于等于开始时间，数据可能过短
                #     raise ValueError(f"数据太短，计算的时间范围无效: st_tm={st_tm}, ed_tm={ed_tm}")
                
                # 预处理数据 - 截取时间段、应用滤波
                emg_processed = IS(emg_data, st_tm=ct_a_tm, ed_tm=ct_b_tm, fs=2000, factor=self.emg_factor)
                # 确保对tau数据使用相同的时间范围
                tau_processed = lowpass_filter(
                    IS(tau_data, st_tm=ct_a_tm, ed_tm=ct_b_tm, fs=100, factor=1), 
                    cutoff=self.cutoff
                )
                
                logging.info(f"预处理后数据: EMG={emg_processed.shape}, TAU={tau_processed.shape}")
                
                # 为每个数据文件创建一个MakeDataset
                dataset = MakeDataset(
                    emg_data=emg_processed,
                    tau_data=tau_processed,
                    device=self.device,
                    batch_size=self.batch_size,
                    ratio=self.ratio,
                    mem_his_num=self.mem_his_num,
                    skip_num=self.skip_num,
                    per_days=self.per_days,
                    noise_rate=self.noise_rate,
                    noise_type=self.noise_type
                )
                
                # 保存数据集对象
                self.action_datasets.append({
                    'action_id': i,
                    'dataset': dataset,
                    'emg_file': emg_file,
                    'tau_file': tau_file,
                    'X_train': dataset.X_train_tensor,
                    'y_train': dataset.y_train_tensor,
                    'X_test': dataset.X_test_tensor,
                    'y_test': dataset.y_test_tensor,
                    'action_name': file_name  # 添加动作名称，方便后续分析
                })
                
                logging.info(f"已成功创建数据集: {file_name}")
            
            except Exception as e:
                logging.error(f"处理文件 {file_name} 时出错: {str(e)}")
                logging.warning(f"跳过文件 {file_name}")

    def _create_train_test_loaders(self):
        """根据指定的交叉验证模式创建训练和测试数据加载器"""
        if self.cross_validation_mode == 'leave_one_out':
            return self._create_leave_one_out_loaders()
        elif self.cross_validation_mode == 'leave_one_trial_out':
            return self._create_leave_one_trial_out_loaders()
        elif self.cross_validation_mode == 'classic':
            return self._create_classic_loaders()
        else:
            raise ValueError(f"不支持的交叉验证模式: {self.cross_validation_mode}")

    def _create_leave_one_out_loaders(self):
        """留一法：将一个动作作为测试集，其余作为训练集"""
        if self.target_action is None:
            raise ValueError("使用'leave_one_out'模式时必须指定target_action")
        
        if self.target_action < 0 or self.target_action >= len(self.action_datasets):
            raise ValueError(f"target_action超出范围，应在0到{len(self.action_datasets)-1}之间")
        
        # 创建训练集
        train_datasets = []
        for i, action_data in enumerate(self.action_datasets):
            if i != self.target_action:  # 排除目标动作
                # 合并训练集和测试集数据，因为我们要将整个非目标动作用于训练
                X_all = torch.cat([action_data['X_train'], action_data['X_test']], dim=0)
                y_all = torch.cat([action_data['y_train'], action_data['y_test']], dim=0)
                train_datasets.append(TensorDataset(X_all, y_all))
        
        # 合并所有训练集
        train_dataset = ConcatDataset(train_datasets)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
        
        # 目标动作作为测试集
        target_data = self.action_datasets[self.target_action]
        # 合并目标动作的训练集和测试集作为整体测试集
        X_test = torch.cat([target_data['X_train'], target_data['X_test']], dim=0)
        y_test = torch.cat([target_data['y_train'], target_data['y_test']], dim=0)
        test_dataset = TensorDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        
        return train_loader, test_loader

    def _create_leave_one_trial_out_loaders(self):
        """
        留一实验法：每个动作有多次实验，将每个动作的一次实验作为测试集
        
        注意：这个实现假设每个动作的数据已经按照实验次序分割好，
        MakeDataset的ratio参数控制了分割点。
        """
        # 训练集：所有动作的训练部分
        train_datasets = [TensorDataset(data['X_train'], data['y_train']) 
                           for data in self.action_datasets]
        train_dataset = ConcatDataset(train_datasets)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
        
        # 测试集：所有动作的测试部分
        test_datasets = [TensorDataset(data['X_test'], data['y_test']) 
                          for data in self.action_datasets]
        test_dataset = ConcatDataset(test_datasets)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        
        return train_loader, test_loader

    def _create_classic_loaders(self):
        """
        经典训练/测试划分：合并所有动作数据，然后按比例划分训练/测试集
        """
        # 合并所有动作的X和y数据
        all_X = torch.cat([data['X_train'] for data in self.action_datasets] + 
                          [data['X_test'] for data in self.action_datasets], dim=0)
        all_y = torch.cat([data['y_train'] for data in self.action_datasets] + 
                          [data['y_test'] for data in self.action_datasets], dim=0)
        
        # 确定训练集大小
        train_size = int(len(all_X) * self.ratio)
        
        # 随机打乱数据
        indices = torch.randperm(len(all_X))
        
        # 划分训练和测试集
        train_indices = indices[:train_size]
        test_indices = indices[train_size:]
        
        train_X = all_X[train_indices]
        train_y = all_y[train_indices]
        test_X = all_X[test_indices]
        test_y = all_y[test_indices]
        
        # 创建数据加载器
        train_dataset = TensorDataset(train_X, train_y)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
        
        test_dataset = TensorDataset(test_X, test_y)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        
        return train_loader, test_loader
    
    def _set_global_params(self):
        """
        设置全局参数，用于模型构建和训练
        这些参数会从第一个数据集中获取
        """
        if not self.action_datasets:
            raise ValueError("没有加载任何数据集")
        
        # 从第一个数据集获取参数
        first_dataset = self.action_datasets[0]['dataset']
        
        # 输入维度参数
        self.length = first_dataset.length
        self.in_dim = first_dataset.in_dim
        self.out_dim = first_dataset.out_dim
        
        # 用于模型构建的张量
        self.X_train_tensor = torch.cat([data['X_train'] for data in self.action_datasets], dim=0)
        self.y_train_tensor = torch.cat([data['y_train'] for data in self.action_datasets], dim=0)
        self.X_test_tensor = torch.cat([data['X_test'] for data in self.action_datasets], dim=0)
        self.y_test_tensor = torch.cat([data['y_test'] for data in self.action_datasets], dim=0)
        
        # 保存整个数据集的数量信息，用于日志和调试
        self.train_samples = sum(len(data['X_train']) for data in self.action_datasets)
        self.test_samples = sum(len(data['X_test']) for data in self.action_datasets)
        
    def _log_data_info(self):
        """记录数据信息到日志"""
        logging.info(f"=== 多动作时域数据集信息 ===")
        logging.info(f"交叉验证模式: {self.cross_validation_mode}")
        
        if self.cross_validation_mode == 'leave_one_out':
            logging.info(f"目标动作索引: {self.target_action}")
            target_action_name = self.action_datasets[self.target_action].get('action_name', f"动作{self.target_action}")
            logging.info(f"测试动作: {target_action_name}")
        
        logging.info(f"动作数量: {len(self.action_datasets)}")
        logging.info(f"训练样本总数: {self.train_samples}")
        logging.info(f"测试样本总数: {self.test_samples}")
        
        logging.info(f"输入维度:")
        logging.info(f"  滑动窗口长度: {self.length}")
        logging.info(f"  输入通道数量: {self.in_dim}")
        logging.info(f"输出维度: {self.out_dim}")
        
        # 记录每个动作的样本数量
        for i, data in enumerate(self.action_datasets):
            action_name = data.get('action_name', f"动作{i}")
            logging.info(f"动作 {i}: {action_name}")
            logging.info(f"  训练样本: {len(data['X_train'])}, 测试样本: {len(data['X_test'])}")
    
    def get_action_loaders(self, action_id):
        """获取特定动作的数据加载器"""
        if action_id < 0 or action_id >= len(self.action_datasets):
            raise ValueError(f"动作ID超出范围，应在0到{len(self.action_datasets)-1}之间")
        
        data = self.action_datasets[action_id]
        train_dataset = TensorDataset(data['X_train'], data['y_train'])
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
        
        test_dataset = TensorDataset(data['X_test'], data['y_test'])
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
        
        return train_loader, test_loader
    
    def get_all_action_loaders(self):
        """返回每个动作的单独数据加载器"""
        action_loaders = []
        
        for i in range(len(self.action_datasets)):
            train_loader, test_loader = self.get_action_loaders(i)
            action_loaders.append({
                'action_id': i,
                'emg_file': self.action_datasets[i]['emg_file'],
                'tau_file': self.action_datasets[i]['tau_file'],
                'action_name': self.action_datasets[i].get('action_name', f"动作{i}"),
                'train_loader': train_loader,
                'test_loader': test_loader
            })
        
        return action_loaders


