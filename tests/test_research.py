"""Tests for the autoresearch method components and the LaBraM plug-in."""

from pathlib import Path

import pytest
import torch

from bci.research.method import HyperAdapter

LABRAM = Path("/workspace/data/bci/pretrained/labram")


def test_hyper_adapter_starts_at_identity_and_learns():
    torch.manual_seed(0)
    h = HyperAdapter(C=8, rank=2, hidden=16)
    ctx = torch.randn(3, 20, 8, 50)
    w, b = h(ctx)
    assert w.shape == (3, 8, 8) and b.shape == (3, 8)
    assert torch.count_nonzero(w) == 0  # U = 0 at init -> identity adapter
    w.sum().backward()
    assert h.out.weight.grad is not None and h.out.weight.grad.abs().sum() > 0  # U receives gradient


@pytest.mark.skipif(not (LABRAM / "model.safetensors").exists(), reason="LaBraM weights not downloaded")
def test_labram_loads_strict_and_runs():
    from bci.plugins.labram import LaBraM
    from bci.raw.preprocess import RELEASE_CHANNELS

    m = LaBraM.from_pretrained(LABRAM, list(RELEASE_CHANNELS)).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 63, 400) * 0.1)
    assert out.shape == (2, 1 + 63 * 2, 200)
    assert torch.isfinite(out).all()
