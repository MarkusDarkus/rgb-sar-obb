import torch
from torch import nn


class FusionModule(nn.Module):
    """Aligned [batch, patches, channels] -> same grid and width."""
    def __init__(self, width, rank=32):
        super().__init__()
        self.gate = nn.Sequential(nn.LayerNorm(2 * width),
                                  nn.Linear(2 * width, rank), nn.GELU(),
                                  nn.Linear(rank, width))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, rgb, sar):
        if rgb.ndim != 3 or sar.shape != rgb.shape:
            raise ValueError("Expected matching B,N,C grids")
        weight = self.gate(torch.cat([rgb, sar], dim=-1)).sigmoid()
        return rgb + weight * (sar - rgb)

