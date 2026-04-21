import json,os
from datetime import datetime
import pytz, torch, time
import torch.nn as nn
from .savers import save_result_df,save_and_cleanup_best_models
from statistics import mean

# 评价与评价指标
def r_squared(y_true, y_pred):
    # Calculate the mean of actual values
    y_mean = torch.mean(y_true)
    # Calculate the total sum of squares (SST)
    ss_total = torch.sum((y_true - y_mean) ** 2)
    # Calculate the residual sum of squares (SSE)
    ss_residual = torch.sum((y_true - y_pred) ** 2)
    # Calculate R^2
    if ss_total == 0:
        return torch.tensor(0.0, device=y_true.device)
    r2 = 1 - (ss_residual / ss_total)
    return r2

def correlation_coefficient(y_true, y_pred):
    # Mean of actual and predicted values
    y_mean = torch.mean(y_true)
    y_pred_mean = torch.mean(y_pred)
    # Calculate numerator (covariance between y_true and y_pred)
    numerator = torch.sum((y_true - y_mean) * (y_pred - y_pred_mean))
    # Calculate denominator (product of standard deviations of y_true and y_pred)
    denominator = torch.sqrt(torch.sum((y_true - y_mean) ** 2) * torch.sum((y_pred - y_pred_mean) ** 2))
    # Calculate correlation coefficient (r)
    if denominator == 0:
        return torch.tensor(0.0, device=y_true.device)
    correlation = numerator / denominator
    return correlation


# 总体评估函数
def val_all_fun(model,test_loader):
    y_test_list,y_pre_test_list = [],[]
    for x_test_batch,y_test_batch in test_loader:
        y_test_list.append(y_test_batch)
        with torch.no_grad():
            y_pred_batch = model(x_test_batch)
            y_pre_test_list.append(y_pred_batch)
    y_pre_test = torch.cat(tuple(y_pre_test_list),dim=0)
    y_pre = y_pre_test
    # y_test = y_test_tensor
    y_test = torch.cat(tuple(y_test_list),dim=0)
    mae = nn.L1Loss()(y_test , y_pre)
    mse = nn.MSELoss()(y_test , y_pre)
    r_squ = r_squared(y_test , y_pre)
    cc = correlation_coefficient(y_test , y_pre)
    return mae.item(),mse.item(),r_squ.item(),cc.item(),y_pre

# 逐通道评估函数
def val_channel_fun(model,test_loader):
    y_test_list,y_pre_test_list = [],[]
    for x_test_batch,y_test_batch in test_loader:
        y_test_list.append(y_test_batch)
        with torch.no_grad():
            y_pred_batch = model(x_test_batch)
            y_pre_test_list.append(y_pred_batch)
    y_pre_test = torch.cat(tuple(y_pre_test_list),dim=0)
    y_pre = y_pre_test
    # y_test = y_test_tensor
    y_test = torch.cat(tuple(y_test_list),dim=0)
    mae_list,mse_list,r_squ_list,cc_list,nrmse_list = [],[],[],[],[]
    for i in range(y_test.shape[1]):
        mae = nn.L1Loss()(y_test[:,i] , y_pre[:,i])
        mse = nn.MSELoss()(y_test[:,i] , y_pre[:,i])
        nrmse = torch.sqrt(mse) / (torch.max(y_test[:,i]) - torch.min(y_test[:,i]))
        r_squ = r_squared(y_test[:,i] , y_pre[:,i])
        cc = correlation_coefficient(y_test[:,i] , y_pre[:,i])
        mae_list.append(mae.item())
        mse_list.append(mse.item())
        nrmse_list.append(nrmse.item())
        r_squ_list.append(r_squ.item())
        cc_list.append(cc.item())
    return mae_list,mse_list,r_squ_list,cc_list,nrmse_list,y_pre

# 评估
def model_evaluate(model,test_loader,loss,
                   epoch,start_time,epoch_time,num_epochs,
                   df_result,checkpoint_dir,msg):
    mae_test_list,mse_test_list,r_squ_test_list,cc_test_list,nrmse_test_list,y_pre_test = val_channel_fun(model,test_loader)
    mae_test,mse_test,r_squ_test,cc_test,y_pre_test = val_all_fun(model,test_loader)

    row = {
        'mae_test_list':mae_test_list, 'mse_test_list':mse_test_list, 'r_squ_test_list':r_squ_test_list,
        'cc_test_list':cc_test_list, 'nrmse_test_list':nrmse_test_list,
        'mae_test':mae_test, 'mse_test':mse_test, 'r_squ_test':r_squ_test, 'cc_test':cc_test}
    df_result.loc[epoch] = row

    # 打印
    if (epoch + 1) % 5 == 0:
        elapsed_time = time.time() - start_time
        epoch_time = elapsed_time - epoch_time
        total_time = elapsed_time+(num_epochs-epoch-1)*(epoch_time/5)
        epoch_time = elapsed_time
        print(f'Epoch [{epoch+1}/{num_epochs}] , Loss: {loss.item():.4f} , ',end='')
        print(f'\tMse_test: {mse_test:.4f}/{mean(mse_test_list):.4f}[{", ".join([f"{x:.4f}" for x in mse_test_list])}]',end='')
        print(f'\tr_squ_test: {r_squ_test:.4f}/{mean(r_squ_test_list):.4f}[{", ".join([f"{x:.4f}" for x in r_squ_test_list])}]' ,end='')
        print(f'\tNRMSE_test: {mean(nrmse_test_list):.4f}[{", ".join([f"{x:.4f}" for x in nrmse_test_list])}]',end='')
        print(f'\t\tTime: {elapsed_time:.2f}s/{total_time:.2f}s')
    # 保存
    checkpoint_dir = checkpoint_dir if checkpoint_dir else 'results\\test'
    if epoch>10:
        save_and_cleanup_best_models(model, epoch, mse_test, checkpoint_dir)
    if (epoch + 1) % 10 == 0:
        save_result_df(df_result,checkpoint_dir,msg)
    return df_result,y_pre_test