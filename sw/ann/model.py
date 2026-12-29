"""Bias-free fully-connected ANN matching config/network.json, with optional QAT."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class _FakeQuantWeightSTE(torch.autograd.Function):
    """Symmetric weight fake-quantization with Straight-Through Estimator."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, qmax: int) -> torch.Tensor:
        w_abs_max = w.detach().abs().max()
        if w_abs_max == 0:
            return w
        scale = w_abs_max / float(qmax)
        return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class _FakeQuantActSTE(torch.autograd.Function):
    """Unsigned activation fake-quantization [0, qmax] with STE."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, a_max: torch.Tensor, qmax: int) -> torch.Tensor:
        ctx.save_for_backward(x, a_max)
        if a_max <= 0:
            return x
        scale = a_max / float(qmax)
        return torch.clamp(torch.round(x / scale), 0, qmax) * scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, a_max = ctx.saved_tensors
        mask = (x >= 0) & (x <= a_max)
        return grad_output * mask.to(grad_output.dtype), None, None


class MLP(nn.Module):
    """Bias-free MLP with ReLU hidden layers, linear output, and optional QAT."""

    def __init__(
        self,
        layers: Sequence[int],
        weight_bits: int | None = None,
        activation_bits: int | None = None,
    ) -> None:
        super().__init__()
        if len(layers) < 2:
            raise ValueError("Need at least input and output layer sizes")
        self.layers_cfg = list(layers)
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits
        self.linears = nn.ModuleList(
            [nn.Linear(layers[i], layers[i + 1], bias=False) for i in range(len(layers) - 1)]
        )
        # Running activation max per hidden layer for QAT
        self.register_buffer("act_max", torch.zeros(max(0, len(layers) - 2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qmax_w = (1 << (self.weight_bits - 1)) - 1 if self.weight_bits is not None else None
        qmax_a = (1 << self.activation_bits) - 1 if self.activation_bits is not None else None

        for idx, layer in enumerate(self.linears[:-1]):
            w = _FakeQuantWeightSTE.apply(layer.weight, qmax_w) if qmax_w is not None else layer.weight
            x = torch.relu(nn.functional.linear(x, w))
            if qmax_a is not None:
                if self.training:
                    batch_max = x.detach().max()
                    if self.act_max[idx] == 0:
                        self.act_max[idx] = batch_max
                    else:
                        self.act_max[idx] = 0.9 * self.act_max[idx] + 0.1 * batch_max
                x = _FakeQuantActSTE.apply(x, self.act_max[idx], qmax_a)

        w_last = (
            _FakeQuantWeightSTE.apply(self.linears[-1].weight, qmax_w)
            if qmax_w is not None
            else self.linears[-1].weight
        )
        return nn.functional.linear(x, w_last)
