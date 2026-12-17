"""Smoke tests: the environment is installed and the core libraries work.

Runs in CI and needs no datasets.
"""

import importlib

import pytest


@pytest.mark.parametrize("module", ["torch", "torchvision", "snntorch", "tonic", "numpy", "matplotlib"])
def test_import(module):
    importlib.import_module(module)


def test_snntorch_lif_forward():
    """A single LIF layer integrates input and spikes once over threshold."""
    import torch
    import snntorch as snn

    lif = snn.Leaky(beta=0.9, threshold=1.0)
    mem = lif.init_leaky()
    x = torch.full((1, 4), 0.4)

    spikes = []
    for _ in range(10):
        spk, mem = lif(x, mem)
        spikes.append(spk)
    spikes = torch.stack(spikes)

    assert spikes.shape == (10, 1, 4)
    assert spikes.sum() > 0, "constant input above leak should produce spikes"
    assert spikes[0].sum() == 0, "should not spike on the first step"


def test_tiny_ann_trains():
    """One optimizer step reduces the loss on a fixed batch."""
    import torch
    from torch import nn

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    x, y = torch.randn(32, 16), torch.randint(0, 10, (32,))

    loss0 = nn.functional.cross_entropy(model(x), y)
    opt.zero_grad()
    loss0.backward()
    opt.step()
    loss1 = nn.functional.cross_entropy(model(x), y)

    assert loss1 < loss0
