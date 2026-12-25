"""Bias-free fully-connected ANN matching config/network.json."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class MLP(nn.Module):
    """Bias-free MLP with ReLU hidden layers and linear output."""

    def __init__(self, layers: Sequence[int]) -> None:
        super().__init__()
        if len(layers) < 2:
            raise ValueError("Need at least input and output layer sizes")
        self.layers_cfg = list(layers)
        self.linears = nn.ModuleList(
            [nn.Linear(layers[i], layers[i + 1], bias=False) for i in range(len(layers) - 1)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.linears[:-1]:
            x = torch.relu(layer(x))
        return self.linears[-1](x)
