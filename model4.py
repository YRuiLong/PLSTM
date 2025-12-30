import torch
import torch.nn as nn
import torch.nn.functional as F

#B
class ExtendedLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dilations=[1 ,2 ,4]):
        super(ExtendedLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dilations = dilations

        # 扩展LSTM层定义
        self.lstm_layers = nn.ModuleList()
        for i in range(num_layers):
            self.lstm_layers.append(
                nn.LSTM(
                    input_size=input_dim if i== 0 else hidden_dim,
                    hidden_size=hidden_dim,
                    batch_first=True
                )
            )

        # 输出层
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        device = x.device

        # 初始化各层状态缓存
        state_buffers = []
        for dilation in self.dilations:
            state_buffers.append({
                'h': torch.zeros(batch_size, self.hidden_dim).to(device),
                'c': torch.zeros(batch_size, self.hidden_dim).to(device)
            })

        outputs = []
        for t in range(seq_len):
            layer_input = x[:, t, :]
            for layer_idx in range(self.num_layers):
                # 根据扩展因子选择历史状态
                if t % self.dilations[layer_idx] == 0:
                    h_prev = state_buffers[layer_idx]['h']
                    c_prev = state_buffers[layer_idx]['c']

                    # LSTM计算
                    _, (h_new, c_new) = self.lstm_layers[layer_idx](
                        layer_input.unsqueeze(1),
                        (h_prev.unsqueeze(0), c_prev.unsqueeze(0))
                    )

                    # 更新状态缓存
                    state_buffers[layer_idx]['h'] = h_new.squeeze(0)
                    state_buffers[layer_idx]['c'] = c_new.squeeze(0)
                    layer_input = h_new.squeeze(0)

            outputs.append(layer_input)

        # 最终输出
        out = torch.stack(outputs, dim=1)
        return self.fc(out[:, -1, :])