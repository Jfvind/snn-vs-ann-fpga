"""Bias-free LIF SNN using snnTorch, matching config/network.json."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import snntorch as snn
from snntorch import surrogate
import torch
from torch import nn


class SNN(nn.Module):
    """Bias-free multi-layer LIF SNN."""

    def __init__(
        self,
        layers: Sequence[int],
        beta: float = 0.875,
        threshold: float = 1.0,
        reset_mechanism: str = "subtract",
    ) -> None:
        super().__init__()
        if len(layers) < 2:
            raise ValueError("Need at least input and output layer sizes")
        self.layers_cfg = list(layers)
        self.beta = beta
        self.threshold = threshold
        self.reset_mechanism = reset_mechanism

        spike_grad = surrogate.fast_sigmoid(slope=25)
        self.linears = nn.ModuleList(
            [nn.Linear(layers[i], layers[i + 1], bias=False) for i in range(len(layers) - 1)]
        )
        self.lifs = nn.ModuleList(
            [
                snn.Leaky(
                    beta=beta,
                    threshold=threshold,
                    reset_mechanism=reset_mechanism,
                    spike_grad=spike_grad,
                    init_hidden=False,
                )
                for _ in range(len(layers) - 1)
            ]
        )

    def forward(self, x_spikes: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Forward pass over time-major input spikes (T, B, N_in).

        Returns:
            out_spikes: (T, B, N_out)
            mems: list of (T, B, N_l) membrane potentials per layer
        """
        timesteps = x_spikes.shape[0]
        mems_state = [lif.init_leaky() for lif in self.lifs]
        out_spikes = []
        mem_histories: List[List[torch.Tensor]] = [[] for _ in self.lifs]

        for t in range(timesteps):
            cur = x_spikes[t]
            for idx, (linear, lif) in enumerate(zip(self.linears, self.lifs)):
                cur_in = linear(cur)
                spk, mem_next = lif(cur_in, mems_state[idx])
                mems_state[idx] = mem_next
                mem_histories[idx].append(mem_next)
                cur = spk
            out_spikes.append(cur)

        return torch.stack(out_spikes, dim=0), [torch.stack(mh, dim=0) for mh in mem_histories]
