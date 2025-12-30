import torch
import torch.nn as nn
from fftKAN import *
from effKAN import *
import sys

from FredNormer import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft as fft
import pywt
class CNN_LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, kernel_size=9):
        super(CNN_LSTM, self).__init__()
        self.hidden_dim = hidden_dim  # LSTM的隐藏层维度
        self.num_layers = num_layers  # LSTM层数
        # CNN部分：卷积层和池化层
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=kernel_size, padding=1)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=kernel_size, padding=1)
        self.pool = nn.MaxPool1d(2)  # 池化层
        # LSTM部分
        self.lstm = nn.LSTM(input_size=64, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        # 全连接层，将LSTM的输出转化为最终输出
        self.fc = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        # CNN部分：卷积 -> 激活 -> 池化
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        # 将CNN输出展平以适应LSTM输入
        x = x.transpose(1, 2)  # 转换为 (batch_size, seq_len, feature) 的形状
        # 初始化LSTM的隐藏状态和细胞状态
        device = x.device
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device)
        # LSTM部分
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))  # LSTM前向传播
        # 获取LSTM的最后一个时间步的输出，并通过全连接层得到最终预测
        out = self.fc(out[:, -1, :])  # 只使用最后一个时间步的输出
        return out


class LSTMWithMCDropout(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout=0.2):
        super(LSTMWithMCDropout, self).__init__()
        self.hidden_dim = hidden_dim  # 隐藏层维度
        self.num_layers = num_layers  # LSTM层的数量

        # LSTM网络层
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        # 全连接层，用于将LSTM的输出转换为最终的输出维度
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        device = x.device
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device).requires_grad_()
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device).requires_grad_()
        # 前向传播LSTM，返回输出和最新的隐藏状态与细胞状态
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # 将LSTM的最后一个时间步的输出通过全连接层
        out = self.fc(out[:, -1, :])
        return out

    def forward_mc(self, x, n_iter=100):
        """ 使用 Monte Carlo Dropout 进行多次前向传播 """
        self.train()  # 确保模型在训练模式下（启用 Dropout）
        preds = []
        for _ in range(n_iter):
            preds.append(self(x))
        # 计算均值和标准差
        preds = torch.stack(preds, dim=0)
        mean_pred = preds.mean(dim=0)
        std_pred = preds.std(dim=0)
        return mean_pred, std_pred



class LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(LSTM, self).__init__()
        self.hidden_dim = hidden_dim  # 隐藏层维度
        self.num_layers = num_layers  # LSTM层的数量

        # LSTM网络层
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        # 全连接层，用于将LSTM的输出转换为最终的输出维度
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        device = x.device
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device).requires_grad_()
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device).requires_grad_()
        # 前向传播LSTM，返回输出和最新的隐藏状态与细胞状态
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # 将LSTM的最后一个时间步的输出通过全连接层
        out = self.fc(out[:, -1, :])
        return out


class LSTM_Attention(nn.Module):
    def __init__(self,input_dim, feature_size, timestep, hidden_size, num_layers, num_heads, output_size):
        super(LSTM_Attention, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM层
        self.lstm = nn.LSTM(input_dim,feature_size, hidden_size, num_layers, batch_first=True)

        # 注意力层
        self.attention = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True,
                                               dropout=0.4)

        # 输出层
        self.fc1 = nn.Linear(hidden_size * timestep, 256)
        self.fc2 = nn.Linear(256, output_size)

        # 激活函数
        self.relu = nn.ReLU()

    def forward(self, x, hidden=None):
        # 获取当前设备（cuda 或 cpu）
        device = x.device
        batch_size = x.shape[0]  # 获取批次大小

        # 初始化隐层状态
        if hidden is None:
            h_0 = x.data.new(self.num_layers, batch_size, self.hidden_size).to(device).fill_(0).float()
            c_0 = x.data.new(self.num_layers, batch_size, self.hidden_size).to(device).fill_(0).float()
        else:
            h_0, c_0 = hidden

        # LSTM运算
        output, (h_0, c_0) = self.lstm(x, (h_0, c_0))  # output[32, 18, 64] batch_size, timestamp, hiddensize
        # print(output.shape)

        # 注意力计算
        attention_output, attn_output_weights = self.attention(output, output, output)
        # print(attention_output.shape) # [32, 18, 64]
        #         print(attn_output_weights.shape) # [20, 18, 32]

        # 展开
        output = attention_output.flatten(start_dim=1)  # [32, 1280]
        # 全连接层
        output = self.fc1(output)  # [32, 256]
        output = self.relu(output)

        output = self.fc2(output)  # [32, output_size]

        return output

class LSTM_ekan(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(LSTM_ekan, self).__init__()
        self.hidden_dim = hidden_dim  # 隐藏层维度
        self.num_layers = num_layers  # LSTM层的数量

        # LSTM网络层
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        # 全连接层，用于将LSTM的输出转换为最终的输出维度
        self.e_kan = KAN([hidden_dim, output_dim])

    def forward(self, x):

        # 获取当前设备（cuda 或 cpu）
        device = x.device
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device).requires_grad_()
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device).requires_grad_()
        # 前向传播LSTM，返回输出和最新的隐藏状态与细胞状态
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # 将LSTM的最后一个时间步的输出通过全连接层
        out = self.e_kan(out[:, -1, :])
        return out

class GRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(GRU, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # GRU网络层
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        # 全连接层，与LSTM相同
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        device = x.device
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device).requires_grad_()
        # 前向传播GRU
        out, hn = self.gru(x, h0.detach())
        # 将GRU的最后一个时间步的输出通过全连接层
        out = self.fc(out[:, -1, :])
        return out

class GRU_ekan(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(GRU_ekan, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # GRU网络层
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        # 全连接层，与LSTM相同
        self.e_kan = KAN([hidden_dim,10, output_dim])
    def forward(self, x):
        device = x.device
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device).requires_grad_()
        # 前向传播GRU
        out, hn = self.gru(x, h0.detach())
        # 将GRU的最后一个时间步的输出通过全连接层
        out = self.e_kan(out[:, -1, :])
        return out

class BiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(BiLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 双向LSTM网络层
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True)
        # 注意：因为是双向，所以全连接层的输入是 hidden_dim * 2
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):

        # 获取当前设备（cuda 或 cpu）
        device = x.device
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(device).requires_grad_()
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(device).requires_grad_()
        # 前向传播双向LSTM
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # 取双向的最后一个时间步的输出
        out = self.fc(out[:, -1, :])
        return out


class FredBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, seq_length):
        super(FredBiLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.seq_length = seq_length

        # 频域归一化模块
        self.frednormer = FredNormer(num_channels=input_dim, seq_length=seq_length)

        # 双向LSTM网络
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        # 线性层
        self.fc = nn.Linear(2 * hidden_dim, output_dim)

    def forward(self, x):
        """前向传播"""
        # 获取当前设备（cuda 或 cpu）
        device = x.device

        # 频域归一化
        x = self.frednormer(x)

        # 初始化 LSTM 隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(device)
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(device)

        # 通过 BiLSTM
        bilstm_out, _ = self.bilstm(x, (h0, c0))  # BiLSTM输出: [batch, seq_len, 2*hidden_dim]

        # 取最后一个时间步的输出
        out = bilstm_out[:, -1, :]  # [batch, 2*hidden_dim]

        # 通过全连接层
        out = self.fc(out)  # [batch, output_dim]

        return out







class BiLSTM_Calibrated(nn.Module):#(0.2)
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers


        # 自适应风速校准参数（融合不同高度的风速）
        self.W_raw = nn.Parameter(torch.Tensor(1))  # 原始权重（通过sigmoid约束到[0,1]）
        self.b = nn.Parameter(torch.Tensor(1))  # 截距项

        # 双向LSTM网络层（输入维度=历史功率1 + 校准风速1 + 其他特征4 = 6）
        self.lstm = nn.LSTM(6, hidden_dim, num_layers, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

        # 参数初始化
        nn.init.constant_(self.W_raw, 0.5)  # 初始权重对应sigmoid(0.5)=0.5
        nn.init.constant_(self.b, 0.0)

    def forward(self, x):
        """
        输入x维度：(batch_size, time_steps, 7)
        特征顺序（对应args.input_features）：
        0: Atmospheric Pressure
        1: 10m Wind Speed
        2: 10m Wind Direction
        3: Temperature
        4: 100m Wind Speed
        5: 100m Wind Direction
        6: Power（历史功率）
        """
        device = x.device

        # 提取关键特征 ------------------------------------------------------
        power_prev = x[:, :, 6]  # 历史功率 (batch_size, time_steps)
        S_100m = x[:, :, 4]  # 100m风速 (batch_size, time_steps)
        S_10m_prev = x[:, :, 1]  # 10m风速 (batch_size, time_steps)

        # 其他气象特征（大气压 + 10m风向 + 温度 + 100m风向）
        other_features = torch.cat([
            x[:, :, 0:1],  # Atmospheric Pressure (索引0)
            x[:, :, 2:3],  # 10m Wind Direction (索引2)
            x[:, :, 3:4],  # Temperature (索引3)
            x[:, :, 5:6]  # 100m Wind Direction (索引5)
        ], dim=2)  # (batch_size, time_steps, 4)

        # 自适应风速校准 ------------------------------------------------------
        W = torch.sigmoid(self.W_raw)  # 约束权重到[0,1]
        S_calibrated = W * S_100m + (1 - W) * S_10m_prev + self.b

        # 合并所有特征：[历史功率, 校准风速, 大气压, 10m风向, 温度, 100m风向]
        combined_features = torch.cat([
            power_prev.unsqueeze(2),  # (batch_size, time_steps, 1)
            S_calibrated.unsqueeze(2),  # (batch_size, time_steps, 1)
            other_features  # (batch_size, time_steps, 4)
        ], dim=2)  # 最终维度: (batch_size, time_steps, 6)

        # 初始化隐藏状态 ------------------------------------------------------
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(device)
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(device)

        # 双向LSTM前向传播 ----------------------------------------------------
        out, _ = self.lstm(combined_features, (h0.detach(), c0.detach()))

        # 取最后一个时间步输出并全连接 -------------------------------------------
        out = self.fc(out[:, -1, :])
        return out












class BiLSTM_ekan(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(BiLSTM_ekan, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 双向LSTM网络层
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True)
        # 注意：因为是双向，所以全连接层的输入是 hidden_dim * 2
        self.e_kan = KAN([hidden_dim* 2, 10, output_dim])

    def forward(self, x):
        # 获取当前设备（cuda 或 cpu）
        device = x.device
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(device).requires_grad_()
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(device).requires_grad_()
        # 前向传播双向LSTM
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # 取双向的最后一个时间步的输出
        out = self.e_kan(out[:, -1, :])
        return out

class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_outputs, num_channels, kernel_size=2, dropout=0.2,use_kan=True):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size, padding=(kernel_size-1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)
        self.fc = nn.Linear(num_channels[-1], num_outputs)  # 修改以匹配输出特征数

    def forward(self, x):
        x = x.transpose(1, 2)  # 将 batch_size, sequence_length, num_features 转换为 batch_size, num_features, sequence_length
        x = self.network(x)
        x = x[:, :, -1]  # 选择每个序列的最后一个输出
        x = self.fc(x)
        return x


class TemporalConvNet_ekan(nn.Module):
    def __init__(self, num_inputs, num_outputs, num_channels, kernel_size=2, dropout=0.2,use_kan=True):
        super(TemporalConvNet_ekan, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size, padding=(kernel_size-1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)
        self.e_kan = KAN([num_channels[-1],10, num_outputs])

    def forward(self, x):
        x = x.transpose(1, 2)  # 将 batch_size, sequence_length, num_features 转换为 batch_size, num_features, sequence_length
        x = self.network(x)
        x = x[:, :, -1]  # 选择每个序列的最后一个输出
        x = self.e_kan(x)
        return x
class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1, self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class Chomp1d(nn.Module):
    def __init__(self, padding):
        super(Chomp1d, self).__init__()
        self.padding = padding

    def forward(self, x):
        ##Chomp1d 是一个简单的自定义层，用于剪切掉因为填充(padding)导致的多余的输出，这是保证因果卷积不看到未来信息的关键。
        return x[:, :, :-self.padding]


class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, num_heads, num_layers, num_outputs,hidden_space, dropout_rate=0.1):
        super(TimeSeriesTransformer, self).__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_outputs = num_outputs
        self.hidden_space=hidden_space

        # Transformer 的 Encoder 部分
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=hidden_space,  # 输入特征维度
            nhead=num_heads,  # 多头注意力机制的头数
            dropout=dropout_rate
        )
        self.transformer_encoder = nn.TransformerEncoder(transformer_layer, num_layers=num_layers)

        # 将 Encoder 的输出通过一个全连接层转换为所需的输出维度
        self.output_layer = nn.Linear(hidden_space, num_outputs)
        self.transform_layer=nn.Linear(input_dim, hidden_space)

    def forward(self, x):
        # 转换输入数据维度以符合 Transformer 的要求：(seq_len, batch_size, feature_dim)

        x = x.permute(1, 0, 2)
        x = self.transform_layer(x)
        # Transformer 编码器
        x = self.transformer_encoder(x)

        # 取最后一个时间步的输出
        x = x[-1, :, :]

        # 全连接层生成最终输出
        x = self.output_layer(x)
        return x

class TimeSeriesTransformer_ekan(nn.Module):
    def __init__(self, input_dim, num_heads, num_layers, num_outputs,hidden_space, dropout_rate=0.1):
        super(TimeSeriesTransformer_ekan, self).__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_outputs = num_outputs
        self.hidden_space=hidden_space

        # Transformer 的 Encoder 部分
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=hidden_space,  # 输入特征维度
            nhead=num_heads,  # 多头注意力机制的头数
            dropout=dropout_rate
        )
        self.transformer_encoder = nn.TransformerEncoder(transformer_layer, num_layers=num_layers)

        # 将 Encoder 的输出通过一个全连接层转换为所需的输出维度
        self.e_kan = KAN([hidden_space, 10, num_outputs])
        self.transform_layer=nn.Linear(input_dim, hidden_space)

    def forward(self, x):
        # 转换输入数据维度以符合 Transformer 的要求：(seq_len, batch_size, feature_dim)

        x = x.permute(1, 0, 2)
        x = self.transform_layer(x)
        # Transformer 编码器
        x = self.transformer_encoder(x)

        # 取最后一个时间步的输出
        x = x[-1, :, :]

        # 全连接层生成最终输出
        x = self.e_kan(x)
        return x




