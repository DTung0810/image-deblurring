import torch
from torch import nn

from diconat.models.attention import NeighborhoodAttention


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, unbiased=False, keepdim=True)
        return (x - mean) / (variance + self.eps).sqrt() * self.weight + self.bias


class DMFN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.input_projection = nn.Conv2d(channels, 2 * channels, 1, bias=False)
        self.depthwise = nn.Conv2d(
            2 * channels, 2 * channels, 3, padding=1, groups=2 * channels, bias=False
        )
        self.output_projection = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        first, second = self.depthwise(self.input_projection(x)).chunk(2, dim=1)
        return self.output_projection(first * second)


class DiNATBlock(nn.Module):
    def __init__(self, channels, heads, dilation, eps=1e-5):
        super().__init__()
        self.attention = NeighborhoodAttention(channels, heads, dilation)
        self.norm1 = ChannelLayerNorm(channels, eps)
        self.gate = nn.Conv1d(1, 1, 3, padding=1, bias=False)
        self.norm2 = ChannelLayerNorm(channels, eps)
        self.dmfn = DMFN(channels)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        normalized = self.norm1(x)
        gate = (
            self.gate(normalized.mean(dim=(1, 2)).unsqueeze(1)).sigmoid().unsqueeze(1)
        )
        attended = x + self.attention(normalized) * gate
        update = self.dmfn(self.norm2(attended).permute(0, 3, 1, 2))
        return attended.permute(0, 3, 1, 2) + update
