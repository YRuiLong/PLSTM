import torch
import torch.nn as nn
from RevIN import *
#A
#RevIN_LSTMmoxing
class RevIN_LSTM(nn.Module):
    def __init__(self, input_dim, output_dim=1, seq_length=48, hidden_dim=20, n_layers=2, affine=True, use_noise=False, sigma=0.1):
        super(RevIN_LSTM, self).__init__()

        # RevIN模块
        self.revin = RevIN(n_series=input_dim, affine=affine,use_noise=use_noise, sigma=sigma)

        # LSTM网络
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True
        )

        # 输出层
        self.fc = nn.Linear(hidden_dim, output_dim)

        # 参数保存
        self.seq_length = seq_length
        self.output_dim = output_dim

    def forward(self, x):
        # x shape: (batch_size, seq_length, input_dim)

        # 1. RevIN归一化
        x_norm, _ = self.revin(x, mode='n')

        # 2. LSTM处理
        lstm_out, _ = self.lstm(x_norm)  # (batch_size, seq_length, hidden_dim)

        # 3. 取最后一个时间步
        out = self.fc(lstm_out[:, -1, :])  # (batch_size, output_dim)

        # 4. RevIN反归一化
        out = out.unsqueeze(1)  # (batch_size, 1, output_dim)
        out = self.revin(out, mode='d')

        return out.squeeze(1)
