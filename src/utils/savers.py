
import json,os
from datetime import datetime
import pytz, torch, time
import torch.nn as nn
import pandas as pd

# 将指标数值结果存为json
def save_result_df(df_result,checkpoint_path,msg,flie_name='result_val_test_df'):
    data_to_save = {
        'msg': msg,
        'df_result': df_result.to_dict()
    }
    json_dir = f'{checkpoint_path}\\{flie_name}.json'
    with open(json_dir, 'w') as json_file:
        json.dump(data_to_save, json_file)  # 使用 indent 参数来格式化输出，使其更易读

# 创建保存的目录，重名的加数字
def create_unique_directory(save_flag=True):
    east_eight_zone = pytz.timezone('Asia/Shanghai')
    current_time_naive = datetime.now()
    current_time_east_eight = current_time_naive.astimezone(east_eight_zone)
    formatted_time = current_time_east_eight.strftime("%Y%m%d%H%M")
    base_path = f'results\\expt_{formatted_time}'
    counter = 1
    new_path = base_path
    while os.path.exists(new_path):
        new_path = f"{base_path}_{counter}"
        counter += 1
    if save_flag:
        os.makedirs(new_path)
    return new_path

# 保存最优网络参数或整个模型
def save_and_cleanup_best_models(model, epoch, mse, checkpoint_dir):
    pth_file = [file for file in os.listdir(checkpoint_dir) if '.pth' in file]
    mse_list = [float(filename.split('mse')[-1].split('.pth')[0]) for filename in pth_file]
    checkpoint_path = os.path.join(checkpoint_dir, f'epoch{epoch}_mse{mse:.6f}.pth')
    # # 保存mse最优的3个模型参数
    # if len(mse_list)<3:
    #     torch.save({
    #             'epoch': epoch,
    #             'model_state_dict': model.state_dict(),
    #             'mse': mse,
    #             'best_model': True  # 标记这是一个最佳模型
    #         }, checkpoint_path)
    # elif mse<max(mse_list):
    #     torch.save({
    #             'epoch': epoch,
    #             'model_state_dict': model.state_dict(),
    #             'mse': mse,
    #             'best_model': True  # 标记这是一个最佳模型
    #         }, checkpoint_path)
    #     for file in os.listdir(checkpoint_dir):
    #         if f'mse{max(mse_list):.6f}' in file:
    #             os.remove(checkpoint_dir+'\\'+file)
    # 保存最优网络参数和结构
    if len(mse_list)<3:
        torch.save(model, checkpoint_path)
    elif mse<max(mse_list):
        torch.save(model, checkpoint_path)
        for file in os.listdir(checkpoint_dir):
            if f'mse{max(mse_list):.6f}' in file:
                os.remove(checkpoint_dir+'\\'+file)



def save_resultSummary_df(df_result,checkpoint_path,msg,file_name='result_val_test_df'):
    json_dir = os.path.join(checkpoint_path, f'{file_name}.json')
    # 如果文件不存在，创建文件并保存数据
    if not os.path.exists(json_dir):
        data_to_save = {
            'msg': msg,
            'df_result': df_result.to_dict(orient='split')  # 保留索引
        }
    else:
        # 如果文件存在，读取现有数据
        with open(json_dir, 'r') as json_file:
            existing_data = json.load(json_file)
        # 更新 msg
        existing_data['msg'] += '\n'+msg
        # 将新数据追加到现有的 df_result 中
        existing_df = pd.DataFrame(**existing_data['df_result'])
        updated_df = pd.concat([existing_df, df_result])
        df_result = df_result.drop_duplicates(subset=['mae_test','mse_test','r_squ_test','cc_test'], keep='last')
        # 更新保存的数据
        data_to_save = {
            'msg': existing_data['msg'],
            'df_result': updated_df.to_dict(orient='split')  # 保留索引
        }
    # 保存更新后的数据到文件
    with open(json_dir, 'w') as json_file:
        json.dump(data_to_save, json_file, indent=4)