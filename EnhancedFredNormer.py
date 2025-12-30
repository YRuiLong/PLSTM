import torch
import torch.nn as nn
import torch.fft as fft
import pywt


class EnhancedFredNormer(nn.Module):
    def __init__(self, num_channels, seq_length,
                 use_ema=True, use_gate=False,
                 use_wavelet=False, eps=1e-5,
                 momentum=0.1, sparse_ratio=0.2):
        super().__init__()
        # 初始化参数
        self.num_channels = num_channels
        self.seq_length = seq_length
        self.freq_length = seq_length // 2 + 1
        self.eps = eps
        self.momentum = momentum
        self.sparse_ratio = sparse_ratio
        self.use_ema = use_ema
        self.use_gate = use_gate
        self.use_wavelet = use_wavelet

        # 统计量缓冲区
        self.register_buffer('mean_amp', torch.zeros(self.freq_length, num_channels))
        self.register_buffer('var_amp', torch.ones(self.freq_length, num_channels))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))

        # 可学习参数
        self.W_r = nn.Parameter(torch.Tensor(self.freq_length, num_channels))
        self.B_r = nn.Parameter(torch.zeros(self.freq_length, num_channels))
        self.W_i = nn.Parameter(torch.Tensor(self.freq_length, num_channels))
        self.B_i = nn.Parameter(torch.zeros(self.freq_length, num_channels))
        nn.init.xavier_uniform_(self.W_r)
        nn.init.xavier_uniform_(self.W_i)

        # 自适应门控
        if self.use_gate:
            self.gate = nn.Sequential(
                nn.Linear(self.freq_length, self.freq_length // 2),
                nn.ReLU(),
                nn.Linear(self.freq_length // 2, self.freq_length),
                nn.Sigmoid()
            )

        # 小波变换
        if self.use_wavelet:
            self.wavelet = pywt.Wavelet('db4')
            self.max_level = pywt.dwt_max_level(seq_length, self.wavelet)

    def update_stats(self, x):
        """EMA更新鲁棒统计量"""
        with torch.no_grad():
            # 多模态特征提取
            if self.use_wavelet:
                coeffs = pywt.wavedec(x.cpu().numpy(), self.wavelet, level=self.max_level)
                amp = torch.tensor(pywt.coeffs_to_array(coeffs)[0]).to(x.device)
            else:
                x_perm = x.permute(0, 2, 1)
                fft_x = fft.rfft(x_perm, dim=-1)
                amp = torch.abs(fft_x).mean(dim=0).permute(1, 0)

            # 鲁棒统计量计算
            median = torch.median(amp, dim=0).values
            q75 = torch.quantile(amp, 0.75, dim=0)
            iqr = q75 - torch.quantile(amp, 0.25, dim=0)

            # EMA更新
            m = self.num_batches_tracked.item()
            self.mean_amp = self.momentum * self.mean_amp + (1 - self.momentum) * median
            self.var_amp = self.momentum * self.var_amp + (1 - self.momentum) * iqr
            self.num_batches_tracked += 1

    def compute_stability(self):
        """稳定性系数计算"""
        return self.mean_amp / (self.var_amp + self.eps)

    def forward(self, x):
        # 差分处理
        x_diff1 = torch.diff(x, dim=1, prepend=torch.zeros_like(x[:, :1]))
        x_diff2 = torch.diff(x_diff1, dim=1, prepend=torch.zeros_like(x_diff1[:, :1]))
        x_diff = x_diff1 + 0.5 * x_diff2

        # FFT主干处理
        x_perm = x_diff.permute(0, 2, 1)
        fft_x = fft.rfft(x_perm, dim=-1)

        # 稀疏化处理
        if 0 < self.sparse_ratio < 1:
            amp = torch.abs(fft_x)
            k = int(self.freq_length * self.sparse_ratio)
            _, topk_idx = torch.topk(amp, k, dim=-1)
            fft_x = torch.gather(fft_x, -1, topk_idx)

        # 频域分解
        real = fft_x.real.permute(0, 2, 1)  # (B,F,C)
        imag = fft_x.imag.permute(0, 2, 1)

        # 门控机制
        if self.use_gate:
            gate = self.gate(real.mean(dim=-1, keepdim=True))
            real *= gate
            imag *= gate

        # 稳定性加权
        stability = self.compute_stability().unsqueeze(0)  # (1,F,C)
        real = real * (stability * self.W_r + self.B_r)
        imag = imag * (stability * self.W_i + self.B_i)

        # 逆FFT
        fft_weighted = torch.complex(real, imag).permute(0, 2, 1)
        x_fft = fft.irfft(fft_weighted, n=self.seq_length, dim=-1)
        x_fft = x_fft.permute(0, 2, 1)  # (B,L,C)

        # 小波分支处理
        x_wave = None
        if self.use_wavelet:
            coeffs = pywt.wavedec(x_diff.cpu().numpy(), self.wavelet, level=self.max_level)
            coeffs = [torch.tensor(c).to(x.device) for c in coeffs]
            # 小波系数处理
            processed_coeffs = []
            for c in coeffs:
                c_real = c.real * (self.mean_amp.unsqueeze(0) * self.W_r + self.B_r)
                c_imag = c.imag * (self.mean_amp.unsqueeze(0) * self.W_i + self.B_i)
                processed_coeffs.append(torch.complex(c_real, c_imag))
            x_wave = pywt.waverec(processed_coeffs, self.wavelet)
            x_wave = torch.tensor(x_wave).to(x.device).permute(0, 2, 1)

        # 多尺度融合
        if self.use_wavelet and x_wave is not None:
            x_normalized = x_fft + 0.3 * x_wave[:, :self.seq_length, :]
        else:
            x_normalized = x_fft

        return x_normalized