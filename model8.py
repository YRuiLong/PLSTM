import torch
import torch.nn as nn
from RevIN import RevIN  # 确保RevIN模块正确实现

#A+B+C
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
        variance = x_mu_sq.sum(dim=1, keepdim=True) / (seq_len - 1 + self.e_lambda)  # 无偏方差
        energy = x_mu_sq / (6 * (variance + self.e_lambda)) + 5
        return x * self.sigmoid(energy)  # 注意力加权


class RevIN_DynamicDilatedLSTM_SimAM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim,
                 dilation_mode='exponential', dilation_base=2,
                 affine=True, use_noise=False, sigma=0.1):
        super().__init__()

        # ------------------ 初始化模块 ------------------
        # RevIN 归一化
        self.revin = RevIN(n_series=input_dim, affine=affine, use_noise=use_noise, sigma=sigma)
        assert output_dim == input_dim, "Output dim must match input for RevIN"

        # 层次化注意力模块（每层一个）
        self.attn_layers = nn.ModuleList([TimeSimAM() for _ in range(num_layers)])

        # 残差连接适配器（当维度变化时使用）
        self.residual_adjust = nn.ModuleList([
            nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
            for i in range(num_layers)
        ])

        # LSTM层栈
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm_layers = nn.ModuleList()
        for i in range(num_layers):
            self.lstm_layers.append(
                nn.LSTM(
                    input_size=input_dim if i == 0 else hidden_dim,
                    hidden_size=hidden_dim,
                    batch_first=True
                )
            )

        # 膨胀率设置
        if dilation_mode == 'exponential':
            self.dilations = [dilation_base  ** i
            for i in range(num_layers)]
        elif dilation_mode == 'linear':
            self.dilations = [i + 1 for i in range(num_layers)]
        else:
            raise ValueError("Unsupported dilation mode")

        # 输出层
        self.fc = nn.Linear(hidden_dim * num_layers, input_dim)

    def forward(self, x):
        # ------------------ 前向传播 ------------------
        # 输入维度: (B, L, D)

        # 1. RevIN归一化
        x_norm, stats = self.revin(x, mode='n')  # (B, L, D)

        # 2. 动态膨胀LSTM处理
        batch_size, seq_len, _ = x_norm.size()
        device = x_norm.device

        # 初始化每层的状态缓存
        state_buffers = [{
            'h': torch.zeros(batch_size, self.hidden_dim).to(device),
            'c': torch.zeros(batch_size, self.hidden_dim).to(device)
        } for _ in range(self.num_layers)]

        all_outputs = []
        for t in range(seq_len):
            layer_input = x_norm[:, t, :]  # (B, D)
            layer_outputs = []

            for layer_idx in range(self.num_layers):
                dilation = self.dilations[layer_idx]

                # 仅在膨胀步满足时更新状态
                if t % dilation == 0:
                    # ------ LSTM计算 ------
                    # 输入形状: (B, 1, input_dim)
                    _, (h_new, c_new) = self.lstm_layers[layer_idx](
                        layer_input.unsqueeze(1),
                        (state_buffers[layer_idx]['h'].unsqueeze(0),
                         state_buffers[layer_idx]['c'].unsqueeze(0))
                    )
                    h_raw = h_new.squeeze(0)  # (B, H)

                    # ------ 注意力+残差连接 ------
                    # 应用层次化注意力
                    h_attn = self.attn_layers[layer_idx](
                        h_raw.unsqueeze(1)  # (B, 1, H)
                    ).squeeze(1)  # (B, H)

                    # 残差连接：注意力输出 + 原始LSTM输出
                    h_res = h_attn + h_raw

                    # 跨层残差（如果输入维度不匹配则线性变换）
                    if layer_idx > 0:
                        adjusted_input = self.residual_adjust[layer_idx](layer_input)
                        h_res = h_res + adjusted_input

                    # 更新状态缓存
                    state_buffers[layer_idx]['h'] = h_res
                    state_buffers[layer_idx]['c'] = c_new.squeeze(0)
                    layer_input = h_res  # 传递到下一层

                # 收集当前层的输出（无论是否更新）
                layer_outputs.append(state_buffers[layer_idx]['h'])

            # 拼接所有层的输出
            all_outputs.append(torch.cat(layer_outputs, dim=1))  # (B, H*num_layers)

        # 3. 时间维度聚合
        temporal_features = torch.stack(all_outputs, dim=1)  # (B, L, H*num_layers)

        # 4. 输出处理（取最后一个时间步）
        out = self.fc(temporal_features[:, -1, :])  # (B, D)

        # 5. RevIN反归一化
        out = self.revin(out.unsqueeze(1), mode='d').squeeze(1)  # (B, D)
        return out