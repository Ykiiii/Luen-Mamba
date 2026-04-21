__version__ = "0.1.0"
__author__ = "Kai Yang"
__email__ = "yangkaiii@163.com"
__all__ = [
    "set_gpu", "IFS", "IS", "creat_noise", "add_noise",
    "butter_bandpass_filter_2d", "notch_filter", "lowpass_filter", "mean_filter", "filter_outliers",
    "get_emg_data", "get_opensim_data", "get_mat_data",
    "MakeDataset", "MakeTimeDatasetMultiAction",
    "create_unique_directory", "model_evaluate", "r_squared", "correlation_coefficient",
    "save_resultSummary_df", "save_and_cleanup_best_models", "save_result_df",
    "plot_training_curves", "plot_multiple_metrics",
    "KamBlock", "CircularArray"
]
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from .utils.filters import set_gpu, IFS, IS, creat_noise, add_noise
from .utils.filters import butter_bandpass_filter_2d, notch_filter, lowpass_filter, mean_filter, filter_outliers
from .utils.readData import get_emg_data, get_opensim_data, get_mat_data
from .utils.evaluateFunction import model_evaluate, r_squared, correlation_coefficient
from .utils.savers import create_unique_directory, save_result_df, save_and_cleanup_best_models, save_resultSummary_df


from .utils.makeTimeDomainData import MakeDataset, MakeTimeDatasetMultiAction
from .utils.plotResult import plot_training_curves, plot_multiple_metrics
from .components.module_LumbaBlock import KamBlock, CircularArray








import logging

# 配置日志记录
logging.basicConfig(
    level=logging.INFO,  # 设置日志级别
    format='%(message)s',  # 设置输出格式
    handlers=[logging.StreamHandler()]  # 设置输出到控制台
    # handlers=[logging.NullHandler()]  # 不输出
)

