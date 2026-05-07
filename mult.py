import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import time
import math, time
from sklearn.metrics import mean_squared_error,r2_score
import plotly.express as px
import plotly.graph_objects as go
from utils import split_data
import argparse
import os
from model1 import *
from model import *
from utils import *
from pathlib import Path
parser = argparse.ArgumentParser()
import re
from model3 import *
from model2 import *
from RevIN_LSTMA import *
from model4 import *
from model5 import *

from model6 import *

from model7 import *
from model8 import *
from model9 import *

from m10 import *

from statsmodels.tsa.stattools import kpss
# 定义文件名清理函数，移除特殊字符
def sanitize_filename(name):
    """将文件名中的非法字符替换为下划线"""
    return re.sub(r'[^\w\s-]', '_', name)

# data
parser.add_argument('--path', type=str, default='/home/zhao/yu/组合模型xin2/Sea data/1F3.csv')
parser.add_argument('--vision', type=bool, default=True)
parser.add_argument('--input_features', type=list, default=['Atmospheric Pressure','10m Wind Speed','10m Wind Direction','Temperature','100m Wind Speed','100m Wind Direction','Power'])
parser.add_argument('--output_features', type=list, default=['Atmospheric Pressure','10m Wind Speed','10m Wind Direction','Temperature','100m Wind Speed','100m Wind Direction','Power'])
parser.add_argument('--window_size', type=int, default=24)

parser.add_argument('--train_test_ratio', type=float, default=0.2)
parser.add_argument('--random_state', type=int, default=34)
parser.add_argument('--use_noise', action='store_true',  # 噪声开关
                   help='启用训练时高斯噪声,store_true')
parser.add_argument('--sigma', type=float, default=0.05,  # 噪声强度
                   help='高斯噪声标准差（默认0.1）')

# 在parser.add_argument部分新增
parser.add_argument('--dilations', type=list, default=[1,2,5],
                   help='各层扩展因子，例如[1,2,4]')

parser.add_argument('--dilation_mode', type=str, default='exponential',
                   choices=['fixed', 'exponential', 'linear'],
                   help='Dilation rate generation mode')
parser.add_argument('--dilation_base', type=int, default=2,
                   help='Base for exponential dilation mode')

# 在 parser.add_argument 部分新增
parser.add_argument('--mask_prob', type=float, default=0.000,
                   help='训练时随机遮蔽输入特征的比例（默认0.2）')

# model
parser.add_argument('--model_name', type=str, default='RevIN_DynamicDilatedLSTM_SimAM',help='LSTM_Calibrated,RevIN_LSTM,FredBiLSTM,BiLSTMCalibrated,selection from '
                                                                  'LSTM,ExtendedLSTM,LSTM_Attention,LSTM-ekan,TCN-ekan,DynamicDilatedLSTM,'
                                                                        'TCN,RevIN_DynamicDilatedLSTM,LSTM_SimAM,Transformer,Transformer-ekan,BiLSTM,BiLSTM-ekan,GRU,GRU-ekan')
parser.add_argument('--dropout', type=float, default=0.1)
parser.add_argument('--hidden_dim', type=int, default=20)
parser.add_argument('--n_layers', type=int, default=3)
parser.add_argument('--seq_length', type=int, default=48)  # 添加在这里
parser.add_argument('--affine', action='store_true',  # 新增参数
                   help='启用RevIN的仿射变换')

# 在parser.add_argument部分新增patch_size参数
parser.add_argument('--patch_size', type=int, default=6, help='Length of each time patch')

# 在parser.add_argument部分添加：
parser.add_argument('--attn_heads', type=int, default=7,
                   help='AttentiveRevIN的头数（默认4）')
parser.add_argument('--attn_dropout', type=float, default=0.1,
                   help='AttentiveRevIN的dropout率（默认0.1）')

##kan
parser.add_argument('--grid_size', type=int, default=200,help='grid')
##TCN
parser.add_argument('--num_channels', type=list, default=[5, 10, 5])
parser.add_argument('--kernel_size', type=int, default=3)
##transformer
parser.add_argument('--num_heads', type=int, default=4)
parser.add_argument('--hidden_space', type=int, default=32)
# training
parser.add_argument('--num_epochs', type=int, default=150)
parser.add_argument('--seed', type=int, default=32)
# optimizer
parser.add_argument('--lr', type=float, default=5e-4, help='Adam learning rate')

args = parser.parse_args(args=[])
args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data = pd.read_csv(args.path)


# 检查并处理缺失值 - 使用前向同步法（前一个有效值填充）
if data.isnull().values.any()or (data == '<NULL>').values.any():
    print("数据包含NaN或'<NULL>'，数据包含NaN，正在使用前向同步法填充...")

    # 将 '<NULL>' 替换为 NaN
    data.replace('<NULL>', pd.NA, inplace=True)

    data.fillna(method='ffill', inplace=True)

# 在特征缩放前提取风速数据索引
wind_speed_idx = args.input_features.index('100m Wind Speed')  # 根据实际特征名称调整

##按照date的值进行排序
data['data'] = pd.to_datetime(data['data'])
data = data.sort_values('data')

## 是否查看数据集可视化
if args.vision==False:
    sns.set_style("darkgrid")
    plt.figure(figsize=(15, 9))
    plt.plot(data[['Power']])
    plt.xticks(range(0, data.shape[0], 5000), data['data'].loc[::50000], rotation=45)
    plt.title('Power', fontsize=18, fontweight='bold')
    plt.xlabel('data', fontsize=18)
    plt.ylabel('Power', fontsize=18)
    plt.show()
else:
    pass
features = data[args.input_features]
scaler = MinMaxScaler(feature_range=(-1, 1))
features_scaled = scaler.fit_transform(features)

target = data[args.output_features]
target_scaler = MinMaxScaler(feature_range=(-1, 1))

target_scaled = target_scaler.fit_transform(target)
# 新增：验证RevIN输入维度
assert features_scaled.shape[1] == len(args.input_features), "输入特征维度不匹配"


one_scaler = MinMaxScaler(feature_range=(-1, 1))
one_scaled = one_scaler.fit_transform(data[['Power']])
output_colnames = args.output_features
param=list(output_colnames)
param_index=range(len(param))
param_index_dict=dict(zip( param_index,param))
x_train, y_train, x_test, y_test = split_data(features_scaled , target_scaled,args.window_size )
print('x_train.shape = ', x_train.shape)
print('y_train.shape = ', y_train.shape)
print('x_test.shape = ', x_test.shape)
print('y_test.shape = ', y_test.shape)
# 注意：pytorch的nn.LSTM input shape=(seq_length, batch_size, input_size)
x_train = torch.from_numpy(x_train).type(torch.Tensor)
x_test = torch.from_numpy(x_test).type(torch.Tensor)
y_train = torch.from_numpy(y_train).type(torch.Tensor)
y_test = torch.from_numpy(y_test).type(torch.Tensor)


if args.model_name=='LSTM':
    model = LSTM(input_dim=len(args.input_features), hidden_dim=args.hidden_dim, num_layers=args.n_layers, output_dim=len(args.output_features))
elif args.model_name=='LSTM-ekan':
    model = LSTM_ekan(input_dim=len(args.input_features), hidden_dim=args.hidden_dim, num_layers=args.n_layers, output_dim=len(args.output_features))
elif args.model_name=='BiLSTM':
    model = BiLSTM(input_dim=len(args.input_features), hidden_dim=args.hidden_dim, num_layers=args.n_layers, output_dim=len(args.output_features))
elif args.model_name=='FredBiLSTM':
    model = FredBiLSTM(
        input_dim=len(args.input_features),
        hidden_dim=args.hidden_dim,
        num_layers=args.n_layers,
        output_dim=len(args.output_features),
        seq_length=args.seq_length,
    )


elif args.model_name=='LSTM_SimAM':
    model = LSTM_SimAM(input_dim=len(args.input_features), hidden_dim=args.hidden_dim, num_layers=args.n_layers, output_dim=len(args.output_features))

# 在现有的模型选择条件语句中添加
elif args.model_name == 'RevIN_DynamicDilatedLSTM':
    model = RevIN_DynamicDilatedLSTM(
        input_dim=len(args.input_features),
        hidden_dim=args.hidden_dim,
        num_layers=args.n_layers,
        output_dim=len(args.output_features),
        dilation_mode=args.dilation_mode,
        dilation_base=args.dilation_base,
        affine=args.affine,
        use_noise=args.use_noise,
        sigma=args.sigma
    )

# 在现有的模型选择条件语句中添加新的分支
elif args.model_name == 'RevIN_DynamicDilatedLSTM_SimAM':
    model = RevIN_DynamicDilatedLSTM_SimAM(
        input_dim=len(args.input_features),
        hidden_dim=args.hidden_dim,
        num_layers=args.n_layers,
        output_dim=len(args.output_features),
        dilation_mode=args.dilation_mode,
        dilation_base=args.dilation_base,
        affine=args.affine,
        use_noise=args.use_noise,
        sigma=args.sigma
    )
elif args.model_name == 'RevIN_LSTMy':
    model = RevIN_LSTMy(
        input_dim=len(args.input_features),
        output_dim=len(args.output_features),
        seq_length=args.seq_length,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        affine=args.affine,
        use_noise=args.use_noise,
        sigma=args.sigma,
        mask_prob=args.mask_prob  # 传递遮蔽概率
    )

# 在模型选择部分添加
elif args.model_name == 'ExtendedLSTM':
    model = ExtendedLSTM(
        input_dim=len(args.input_features),
        hidden_dim=args.hidden_dim,
        num_layers=args.n_layers,
        output_dim=len(args.output_features),
        dilations=args.dilations
    )


elif args.model_name == 'DynamicDilatedLSTM':
    model = DynamicDilatedLSTM(
        input_dim=len(args.input_features),
        hidden_dim=args.hidden_dim,
        num_layers=args.n_layers,
        output_dim=len(args.output_features),
        dilation_mode=args.dilation_mode,
        dilation_base=args.dilation_base
    )

elif args.model_name == 'RevIN_CrossAttnLSTM':
    model = RevIN_DynamicDilatedLSTM_CrossAttn(
        input_dim=len(args.input_features),
        hidden_dim=args.hidden_dim,
        num_layers=args.n_layers,
        output_dim=len(args.output_features),
        dilation_mode=args.dilation_mode,
        dilation_base=args.dilation_base,
        affine=args.affine,
        use_noise=args.use_noise,
        sigma=args.sigma,
        attn_heads=args.attn_heads
    )

# 在模型选择条件语句中添加
elif args.model_name == 'PatchLSTM':
    model = PatchLSTM(
        input_dim=len(args.input_features),
        hidden_dim=args.hidden_dim,
        num_layers=args.n_layers,
        output_dim=len(args.output_features),
        patch_size=args.patch_size
    )

elif args.model_name == 'RevIN_LSTMA':
    model = RevIN_LSTMA(
        input_dim=len(args.input_features),
        output_dim=len(args.output_features),
        seq_length=args.seq_length,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        affine=args.affine,
        attn_heads=args.attn_heads,     # 新增参数
        attn_dropout=args.attn_dropout
    )

elif args.model_name == 'RevIN_LSTM':
    model = RevIN_LSTM(
        input_dim=len(args.input_features),
        output_dim=len(args.output_features), # 必须为1
        seq_length=args.seq_length,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        affine=args.affine,
        use_noise=args.use_noise,  # 传递噪声参数
        sigma=args.sigma

    )
elif args.model_name == 'BiLSTM_Calibrated':
    model = BiLSTM_Calibrated(input_dim=len(args.input_features), hidden_dim=args.hidden_dim, num_layers=args.n_layers,
                   output_dim=len(args.output_features))
elif args.model_name == 'LSTM_Calibrated':
    model = LSTM_Calibrated(input_dim=len(args.input_features), hidden_dim=args.hidden_dim, num_layers=args.n_layers,
                   output_dim=len(args.output_features))
elif args.model_name=='BiLSTM-ekan':
    model = BiLSTM_ekan(input_dim=len(args.input_features), hidden_dim=args.hidden_dim, num_layers=args.n_layers, output_dim=len(args.output_features))
elif args.model_name=='GRU':
    model = GRU(input_dim=len(args.input_features), hidden_dim=args.hidden_dim, num_layers=args.n_layers, output_dim=len(args.output_features))
elif args.model_name=='GRU-ekan':
    model = GRU_ekan(input_dim=len(args.input_features), hidden_dim=args.hidden_dim, num_layers=args.n_layers, output_dim=len(args.output_features))
elif args.model_name=='TCN':
    model = TemporalConvNet(num_inputs=len(args.input_features), num_outputs=len(args.output_features) ,num_channels=args.num_channels, kernel_size=args.kernel_size, dropout=args.dropout)
elif args.model_name=='TCN-ekan':
    model=TemporalConvNet_ekan(num_inputs=len(args.input_features), num_outputs=len(args.output_features) ,num_channels=args.num_channels, kernel_size=args.kernel_size, dropout=args.dropout)
elif args.model_name=='Transformer':
    model = TimeSeriesTransformer(input_dim=len(args.input_features), num_heads=args.num_heads, num_layers=args.n_layers, num_outputs=len(args.output_features), hidden_space=args.hidden_space,dropout_rate=args.dropout)
elif args.model_name=='Transformer-ekan':
    model = TimeSeriesTransformer_ekan(input_dim=len(args.input_features), num_heads=args.num_heads, num_layers=args.n_layers, num_outputs=len(args.output_features), hidden_space=args.hidden_space,dropout_rate=args.dropout)
else:
    print('please choose correct model name')


# 选择设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # 将模型移动到设备
model = model.to(device)
# 将数据移动到设备
x_train = x_train.to(device)
x_test = x_test.to(device)
y_train = y_train.to(device)
y_test = y_test.to(device)

## 损失设定

criterion = torch.nn.MSELoss()

optimiser = torch.optim.Adam(model.parameters(), lr=0.01)

## 统计MSE均方误差和R2决定系数
MSE_hist = np.zeros(args.num_epochs)
R2_hist = np.zeros(args.num_epochs)

RMSE_hist = np.zeros(args.num_epochs)

##开始时间统计和结果保存
start_time = time.time()
result = []

##循环训练
for t in range(args.num_epochs):
    y_train_pred = model(x_train)
    ##损失计算
    loss = criterion(y_train_pred, y_train)
    # 计算 RMSE
    mse = loss.item()
    rmse = math.sqrt(loss.item())

    # 将 tensor 转换为 numpy 进行 R² 计算
    y_train_pred_np = y_train_pred.detach().cpu().numpy()
    y_train_np = y_train.detach().cpu().numpy()

    # 计算 R² 分数
    R2 = r2_score(y_train_np, y_train_pred_np)

    # 打印当前 epoch 的指标
    print(
        f"Epoch {t + 1}/{args.num_epochs} - MSE: {mse:.4f}, RMSE: {rmse:.4f}, R²: {R2:.4f}")

    # 统计每个时间步的损失和R2指标
    MSE_hist[t] = loss.item()
    if R2 < 0:
        R2 = 0
    R2_hist[t] = R2
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()

training_time = time.time() - start_time
print(f"训练时间: {training_time:.2f} 秒")
## 反缩放-恢复正常值
# 将预测值和真实值从张量转换为 NumPy 格式
y_train_pred_np = y_train_pred.detach().cpu().numpy()  # 从张量分离并转为 NumPy
y_train_np = y_train.detach().cpu().numpy()  # 从张量分离并转为 NumPy

# 反缩放-恢复原始数据范围
predict = pd.DataFrame(target_scaler.inverse_transform(y_train_pred_np))  # 反缩放预测值
original = pd.DataFrame(target_scaler.inverse_transform(y_train_np))  # 反缩放真实值

# 打印预测值与原始值的前几行进行检查
print("Predicted values (first few):")
print(predict.head())
print("Original values (first few):")
print(original.head())
##对每个预测单元进行绘图
for i in range(len(args.output_features)):
    sns.set_style("white")
    # 解决画图中文显示问题
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig = plt.figure()
    fig.subplots_adjust(hspace=0.2, wspace=0.2)
    # 计算当前组的行数和列数

    ax = sns.lineplot(x=range(len(original.index)), y=original.loc[:, i], label=f"{param_index_dict[i]}",
                      color='royalblue')
    ax = sns.lineplot(x=range(len(predict.index)), y=predict.loc[:, i], label=f"{args.model_name} ",
                      color='tomato')
    # print(predict.index)
    # print(predict[0])

    ax.set_title(f'{param_index_dict[i]}', size=14, fontweight='bold')
    ax.set_xlabel("time", size=14)
    ax.set_ylabel("power", size=14)
    ax.set_xticklabels('', size=10)

    # 替换文件名中的特殊字符
    feature_name = sanitize_filename(param_index_dict[i])
    Fitting_path = f'../{args.model_name}/train'
    if not os.path.exists(Fitting_path):
        # 使用 os.makedirs() 创建目录
        os.makedirs(Fitting_path)
        print(f"Directory '{Fitting_path}' was created.")
    else:
        print(f"Directory '{Fitting_path}' already exists.")

    plt.savefig(os.path.join(Fitting_path, f'{feature_name}.png'))
##绘制loss曲线和R2决定系数
indication_path=f'../{args.model_name}/train'
plt.plot()
ax = sns.lineplot(data=MSE_hist, color='royalblue')
ax.set_xlabel("Epoch", size = 14)
ax.set_ylabel("Loss", size = 14)
ax.set_title("train loss", size = 14, fontweight='bold')
fig.set_figheight(6)
fig.set_figwidth(16)
plt.savefig(os.path.join(indication_path,'loss'))
plt.show()

plt.plot()
ax = sns.lineplot(data=R2_hist, color='red')
ax.set_xlabel("Epoch", size = 14)
ax.set_ylabel("R2", size = 14)
ax.set_title("R2", size = 14, fontweight='bold')
fig.set_figheight(6)
fig.set_figwidth(16)
plt.savefig(os.path.join(indication_path,'R2'))
plt.show()
y_test_pred = model(x_test)
trainScore = mean_squared_error(y_train.detach().numpy(), y_train_pred.detach().numpy(),squared=False)
r2_train = r2_score(y_train.detach().numpy(), y_train_pred.detach().numpy())
print('Train Score: %.2f RMSE' % (trainScore))
print('Train R^2: %.2f' % (r2_train))
testScore = math.sqrt(mean_squared_error(y_test.detach().numpy(), y_test_pred.detach().numpy()))
r2_test = r2_score(y_test.detach().numpy(), y_test_pred.detach().numpy())
print('Test Score: %.2f RMSE' % (testScore))
print('Test R^2: %.2f' % (r2_test))
result.append(trainScore)
result.append(testScore)
result.append(training_time)

## 反缩放-恢复正常值
y_train_pred = target_scaler.inverse_transform(y_train_pred.detach().numpy())
y_train = target_scaler.inverse_transform(y_train.detach().numpy())
y_test_pred = target_scaler.inverse_transform(y_test_pred.detach().numpy())
y_test = target_scaler.inverse_transform(y_test.detach().numpy())
file_path = 'model_scores.csv'

# 创建一个包含当前模型结果的DataFrame
data = {
    "Train Score": [trainScore],
    "Train R^2": [r2_train],
    "Test Score": [testScore],
    "Test R^2": [r2_test]
}
df = pd.DataFrame(data, index=[args.model_name])

# 检查文件是否存在
if Path(file_path).exists():
    # 文件存在，追加数据
    df.to_csv(file_path, mode='a', header=False)
else:
    # 文件不存在，创建文件并写入数据
    df.to_csv(file_path)
for i in range(len(args.output_features)):
    trainPredictPlot = np.empty_like(target_scaled[:,i]).reshape(-1,1)
    trainPredictPlot[:, :] = np.nan
    trainPredictPlot[args.window_size:len(y_train_pred)+args.window_size, :] = y_train_pred[:,i].reshape(-1,1)

    testPredictPlot = np.empty_like(target_scaled[:,i]).reshape(-1,1)
    testPredictPlot[:, :] = np.nan
    testPredictPlot[len(y_train_pred)+args.window_size-1:len(target_scaled[:,i])-1, :] = y_test_pred[:,i].reshape(-1,1)

    original = one_scaler.inverse_transform(target_scaled[:,i].reshape(-1,1))

    # 绘制图形
    plt.figure(figsize=(10, 6))
    plt.plot(trainPredictPlot, label='Train Prediction', linestyle='-', marker='', color='blue')
    plt.plot(testPredictPlot, label='Test Prediction', linestyle='-', marker='', color='red')
    plt.plot(original, label='实际值', linestyle='-', marker='', color='red')

    plt.title(f'模型- ({param_index_dict[i]})')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.legend()
    output_dir=f'../{args.model_name}/test'
    if not os.path.exists(output_dir):
    # 使用 os.makedirs() 创建目录
        os.makedirs(output_dir)
        print(f"Directory '{output_dir}' was created.")
    else:
        print(f"Directory '{output_dir}' already exists.")
    # 保存图像
    plt.savefig(os.path.join(output_dir, f'{param_index_dict[i]}.png'))
    plt.close()

    print(f"Plot for {param_index_dict[i]} saved in {os.path.join(output_dir, f'{param_index_dict[i]}.png')}")
