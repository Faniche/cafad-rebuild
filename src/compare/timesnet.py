"""timesnet.py | 2026-11-21 | 对比实验方法 | Codex。"""
import torch
from torch import nn
from torch.nn import functional as F


class TimesBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.filters = nn.ModuleList(nn.Conv2d(width, width, k, padding=k // 2) for k in (1, 3, 5))
        self.mix = nn.ModuleList(nn.Conv2d(width, width, k, padding=k // 2) for k in (1, 3, 5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 对每个样本独立找峰值，以免测试批次的其他航班影响该样本的预测。
        _, length, width = x.shape
        spectrum = torch.fft.rfft(x.float(), dim=1).abs().mean(-1)
        _, peaks = spectrum[:, 1:].detach().topk(2, dim=1)
        weights = weights_by_frequency(spectrum, peaks)
        result = torch.zeros_like(x)
        by_period = {length // freq: [] for freq in range(1, length // 2 + 1)}
        for freq in range(1, length // 2 + 1):
            by_period[length // freq].append(freq)
        for period, frequencies in by_period.items():
            coeff = weights[:, frequencies[0]:frequencies[-1]+1].sum(1)
            padded = ((length + period - 1) // period) * period
            raster = F.pad(x, (0, 0, 0, padded - length)).reshape(x.size(0), -1, period, width)
            raster = raster.permute(0, 3, 1, 2)
            hidden = F.gelu(sum(layer(raster) for layer in self.filters) / len(self.filters))
            output = sum(layer(hidden) for layer in self.mix) / len(self.mix)
            restored = output.permute(0, 2, 3, 1).reshape(x.size(0), padded, width)[:, :length]
            result = result + coeff[:, None, None] * restored
        return x + result


def weights_by_frequency(spectrum, peaks):
    mask = (peaks[:, :, None]+1 == torch.arange(spectrum.size(1), device=spectrum.device))
    strengths = (mask * spectrum[:, None]).sum(2)
    return (mask * strengths.softmax(1)[:, :, None]).sum(1)


class Model(nn.Module):
    def __init__(self, features: int, steps: int, width: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(features, width), TimesBlock(width), nn.LayerNorm(width))
        self.head = nn.Linear(steps * width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x).flatten(1)).squeeze(-1)
