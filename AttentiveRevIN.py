import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentiveRevIN(nn.Module):
    def __init__(self, n_series, affine=True, n_heads=7, dropout=0.1):
        super().__init__()
        self.n_series = n_series
        self.affine = affine
        self.n_heads = n_heads

        # 多头注意力层（用于动态统计量计算）
        self.attn = nn.MultiheadAttention(
            embed_dim=n_series,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )

        # 可学习的仿射参数生成网络
        if self.affine:
            self.gamma_net = nn.Sequential(
                nn.Linear(n_series, 4 * n_series),
                nn.GELU(),
                nn.Linear(4 * n_series, n_series)
            )
            self.beta_net = nn.Sequential(
                nn.Linear(n_series, 4 * n_series),
                nn.GELU(),
                nn.Linear(4 * n_series, n_series)
            )
        else:
            self.gamma, self.beta = 1.0, 0.0

    def preget(self, batch_x):
        """基于注意力的动态统计量计算"""
        # batch_x: [B, T, D]
        B, T, D = batch_x.shape

        # 1. 注意力权重计算
        attn_out, attn_weights = self.attn(
            query=batch_x,
            key=batch_x,
            value=batch_x
        )  # attn_out: [B, T, D]

        # 2. 加权均值计算
        weighted_mean = torch.mean(attn_out, dim=1, keepdim=True)  # [B, 1, D]

        # 3. 加权方差计算
        weighted_var = torch.var(attn_out, dim=1, keepdim=True)  # [B, 1, D]

        self.avg = weighted_mean.detach()
        self.var = weighted_var.detach()

    def forward_process(self, batch_input):
        # 标准化处理
        temp = (batch_input - self.avg) / torch.sqrt(self.var + 1e-8)

        # 动态仿射变换
        if self.affine:
            # 基于注意力上下文生成参数
            gamma = self.gamma_net(self.avg.squeeze(1)).unsqueeze(1)  # [B,1,D]
            beta = self.beta_net(self.avg.squeeze(1)).unsqueeze(1)  # [B,1,D]
            return temp * gamma + beta
        else:
            return temp

    def inverse_process(self, batch_input):
        if self.affine:
            gamma = self.gamma_net(self.avg.squeeze(1)).unsqueeze(1)
            beta = self.beta_net(self.avg.squeeze(1)).unsqueeze(1)
            return (batch_input - beta) / gamma * torch.sqrt(self.var + 1e-8) + self.avg
        else:
            return batch_input * torch.sqrt(self.var + 1e-8) + self.avg

    # 保持原有接口方法...
    def normalize(self, batch_x, dec_inp=None):
        self.preget(batch_x)
        batch_x = self.forward_process(batch_x)
        dec_inp = None if dec_inp is None else self.forward_process(dec_inp)
        return batch_x, dec_inp

    def denormalize(self, batch_x):
        return self.inverse_process(batch_x)

    def forward(self, batch_x, mode='n', dec=None):
        if mode == 'n':
            return self.normalize(batch_x, dec)
        elif mode == 'd':
            return self.denormalize(batch_x)