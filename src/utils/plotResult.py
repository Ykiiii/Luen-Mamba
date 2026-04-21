import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

def plot_training_curves(results_dict, metric='r_squ_test', title=None, 
                        figsize=(8, 5), inset_config=None, 
                        colors=None, alpha=0.7, save_path=None):
    """
    绘制训练过程曲线，支持多个模型结果对比
    
    Parameters:
    -----------
    results_dict : dict
        包含训练结果的字典，键为模型名称，值为包含指标的DataFrame或Series
        例如: {'DSAMam': DSAMam_df_result, 'DSALuen': DSALuen_df_result}
    metric : str, default 'r_squ_test'
        要绘制的指标名称
    title : str, optional
        图表标题，如果为None则自动生成
    figsize : tuple, default (8, 5)
        图表大小
    inset_config : dict, optional
        子图配置，包含以下键：
        - 'enable': bool, 是否启用子图
        - 'x_range': tuple, 子图x轴范围，如(80, None)表示从第80个epoch到结束
        - 'width': str, 子图宽度，如"80%"
        - 'height': str, 子图高度，如"60%"
        - 'loc': str, 子图位置，如'lower right'
        - 'bbox_to_anchor': tuple, 子图位置微调
    colors : list, optional
        颜色列表，如果为None则使用默认颜色
    alpha : float, default 0.7
        线条透明度
    save_path : str, optional
        保存路径，如果提供则保存图片
        
    Returns:
    --------
    fig, ax : matplotlib objects
        返回图表对象
    """
    
    # 默认颜色列表
    if colors is None:
        colors = ['orange', 'green', 'red', 'blue', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    
    # 获取数据
    data_arrays = []
    labels = []
    
    for i, (model_name, result_data) in enumerate(results_dict.items()):
        # 提取指定指标的数据
        if hasattr(result_data, metric):
            data = np.array(result_data[metric])
        elif isinstance(result_data, dict) and metric in result_data:
            data = np.array(result_data[metric])
        else:
            raise ValueError(f"Metric '{metric}' not found in {model_name} results")
        
        data_arrays.append(data)
        labels.append(model_name)
    
    # 确定绘图的epoch数量（取最小值）
    num_epochs = min([len(data) for data in data_arrays])
    x = np.linspace(1, num_epochs, num_epochs)
    
    # 截取数据到相同长度
    data_arrays = [data[:num_epochs] for data in data_arrays]
    
    # 创建主图
    fig, ax = plt.subplots(figsize=figsize)
    
    # 绘制主图
    for i, (data, label) in enumerate(zip(data_arrays, labels)):
        color = colors[i % len(colors)]
        ax.plot(x, data, color=color, label=f'{label} Testing {metric.replace("_", " ").title()}', alpha=alpha)
    
    ax.grid(True, linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(f'Testing {metric.replace("_", " ").title()}')
    
    if title is None:
        title = f'{metric.replace("_", " ").title()} over Epochs'
    ax.set_title(title)
    ax.legend()
    
    # 添加子图（如果配置了）
    if inset_config and inset_config.get('enable', False):
        # 默认子图配置
        default_inset = {
            'width': "80%",
            'height': "60%", 
            'loc': 'lower right',
            'bbox_to_anchor': (0.1, 0.3, 0.8, 0.8),
            'x_range': (80, num_epochs)
        }
        default_inset.update(inset_config)
        
        # 创建子图
        inset_ax = inset_axes(ax, 
                             width=default_inset['width'], 
                             height=default_inset['height'], 
                             loc=default_inset['loc'],
                             bbox_to_anchor=default_inset['bbox_to_anchor'], 
                             bbox_transform=ax.transAxes)
        
        # 绘制子图
        for i, (data, label) in enumerate(zip(data_arrays, labels)):
            color = colors[i % len(colors)]
            inset_ax.plot(x, data, color=color, alpha=alpha)
        
        # 设置子图范围
        x1, x2 = default_inset['x_range']
        if x2 is None:
            x2 = num_epochs
            
        # 计算y轴范围
        y_data_in_range = [data[x1:x2] for data in data_arrays]
        ymax = max([data.max() for data in y_data_in_range])
        ymin = min([data.min() for data in y_data_in_range])
        y_margin = (ymax - ymin) * 0.15
        
        inset_ax.set_xlim(x1, x2)
        inset_ax.set_ylim(ymin - y_margin, ymax + y_margin)
        inset_ax.grid(True, linestyle='--')
        inset_ax.set_ylabel(metric.replace("_", " ").title())
        
        # 添加连接线
        mark_inset(ax, inset_ax, loc1=2, loc2=4, fc="none", ec="0.5", linestyle="--")
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, ax

def plot_multiple_metrics(results_dict, metrics=['r_squ_test', 'mse_test'], 
                         figsize_per_plot=(8, 5), inset_config=None, save_dir=None):
    """
    绘制多个指标的训练曲线
    
    Parameters:
    -----------
    results_dict : dict
        模型结果字典
    metrics : list
        要绘制的指标列表
    figsize_per_plot : tuple
        每个子图的大小
    inset_config : dict
        子图配置
    save_dir : str
        保存目录
    """
    
    for metric in metrics:
        fig, ax = plot_training_curves(
            results_dict=results_dict,
            metric=metric,
            figsize=figsize_per_plot,
            inset_config=inset_config,
            save_path=f"{save_dir}/{metric}_curves.png" if save_dir else None
        )
        plt.show()
