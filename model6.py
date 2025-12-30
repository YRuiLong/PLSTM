import torch
import torch.nn as nn

#C
class TimeSimAM(nn.Module):
    """1D时序版SimAM（适配LSTM输出形状）"""

    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        # 输入形状: (batch_size, seq_len, hidden_dim)
        batch, seq_len, feat_dim = x.shape
        mu = x.mean(dim=1, keepdim=True)  # 沿时间步计算均值
        x_mu_sq = (x - mu).pow(2)
        variance = x_mu_sq.sum(dim=1, keepdim=True) / (seq_len )  # 无偏方差
        energy = x_mu_sq / (7 * (variance + self.e_lambda)) + 5
        return x * self.sigmoid(energy)  # 注意力加权


class LSTM_SimAM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(LSTM_SimAM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 原始LSTM组件
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)

        # 新增SimAM模块
        self.simam = TimeSimAM()

        # 全连接层
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        device = x.device
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device)

        # LSTM前向传播
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))  # 输出形状: (batch, seq_len, hidden_dim)

        # 加入SimAM时序注意力
        weighted_out = self.simam(out)  # 形状保持 (batch, seq_len, hidden_dim)

        # 取最后一个时间步 + 全连接
        out = self.fc(weighted_out[:, -1, :])
        return out