import torch
import torch.nn as nn
from RevIN import RevIN  # 假设已有正确的RevIN实现
import torch.nn.functional as F

#A+B

class RevIN_DynamicDilatedLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim,
                 dilation_mode='exponential', dilation_base=2,
                 affine=True, use_noise=False, sigma=0.1):
        super().__init__()

        # 添加RevIN模块
        self.revin = RevIN(n_series=input_dim, affine=affine,
                           use_noise=use_noise, sigma=sigma)

        # 保持输出维度与输入一致以适应RevIN
        assert output_dim == input_dim, "Output dim must match input for RevIN"

        # 原始模型组件
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 膨胀率设置
        if dilation_mode == 'exponential':
            self.dilations = [dilation_base ** i for i in range(num_layers)]
        elif dilation_mode == 'linear':
            self.dilations = [i + 1 for i in range(num_layers)]
        else:
            raise ValueError("Unsupported dilation mode")

        # LSTM层栈
        self.lstm_layers = nn.ModuleList()
        for i in range(num_layers):
            self.lstm_layers.append(
                nn.LSTM(input_size=input_dim if i == 0 else hidden_dim,
                        hidden_size=hidden_dim,
                        batch_first=True)
            )

        # 输出层调整
        self.fc = nn.Linear(hidden_dim * num_layers, input_dim)  # 输出维度匹配RevIN

    def forward(self, x):
        # 输入维度: (B, L, D)

        # 1. RevIN归一化
        x_norm, stats = self.revin(x, mode='n')  # 获取归一化数据和统计量

        # 2. 原始模型处理流程
        batch_size, seq_len, _ = x_norm.size()
        device = x_norm.device

        state_buffers = [{
            'h': torch.zeros(batch_size, self.hidden_dim).to(device),
            'c': torch.zeros(batch_size, self.hidden_dim).to(device)
        } for _ in range(self.num_layers)]

        all_outputs = []
        for t in range(seq_len):
            layer_input = x_norm[:, t, :]
            layer_outputs = []

            for layer_idx in range(self.num_layers):
                dilation = self.dilations[layer_idx]

                if t % dilation == 0:
                    h_prev = state_buffers[layer_idx]['h']
                    c_prev = state_buffers[layer_idx]['c']

                    _, (h_new, c_new) = self.lstm_layers[layer_idx](
                        layer_input.unsqueeze(1),
                        (h_prev.unsqueeze(0), c_prev.unsqueeze(0))
                    )

                    state_buffers[layer_idx]['h'] = h_new.squeeze(0)
                    state_buffers[layer_idx]['c'] = c_new.squeeze(0)
                    layer_input = h_new.squeeze(0)

                layer_outputs.append(state_buffers[layer_idx]['h'])

            all_outputs.append(torch.cat(layer_outputs, dim=1))

        # 3. 最终输出处理
        out = torch.stack(all_outputs, dim=1)  # (B, L, H*num_layers)
        out = self.fc(out[:, -1, :])  # 取末时间步 (B, D)

        # 4. RevIN反归一化
        out = out.unsqueeze(1)  # 添加时间维度 (B, 1, D)
        out = self.revin(out, mode='d')  # 应用反归一化

        return out.squeeze(1)  # 输出 (B, D)