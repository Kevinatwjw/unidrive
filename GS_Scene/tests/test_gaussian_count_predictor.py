"""GaussianCountPredictor (budget-delta refiner) 单测。"""

from __future__ import annotations

import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.gaussian_count_predictor import GaussianCountPredictor


def test_predictor_output_shapes() -> None:
    torch.manual_seed(42)
    N, dim = 10, 128
    pred = GaussianCountPredictor(voxel_feat_dim=dim, hidden=64, n_priors=6, delta_max=0.15)
    pooled = torch.randn(N, dim)
    priors = torch.randn(N, 6)
    delta = pred(pooled, priors)
    assert delta.shape == (N, 1)


def test_predictor_zero_init_gives_half() -> None:
    """末层零初始化 → tanh(0)=0 → delta==0。"""
    torch.manual_seed(0)
    dim = 64
    pred = GaussianCountPredictor(voxel_feat_dim=dim, hidden=32, n_priors=6, delta_max=0.15)
    pooled = torch.zeros(4, dim)
    priors = torch.zeros(4, 6)
    delta = pred(pooled, priors)
    assert delta.abs().max().item() == 0.0


def test_predictor_gradient_flows() -> None:
    """验证 delta 的梯度能到达 MLP 参数。"""
    torch.manual_seed(1)
    N, dim = 5, 32
    pred = GaussianCountPredictor(voxel_feat_dim=dim, hidden=16, n_priors=6, delta_max=0.15)
    pooled = torch.randn(N, dim, requires_grad=True)
    priors = torch.randn(N, 6, requires_grad=True)
    delta = pred(pooled, priors)
    loss = delta.sum()
    loss.backward()
    mlp_last = pred.mlp[-1]
    assert mlp_last.bias.grad is not None
    assert mlp_last.bias.grad.abs().sum().item() > 0
    mlp_first = pred.mlp[0]
    assert mlp_first.weight.grad is not None


def test_predictor_2d_input() -> None:
    """基础 shape / dtype 检查。"""
    torch.manual_seed(2)
    N, dim = 8, 64
    pred = GaussianCountPredictor(voxel_feat_dim=dim, n_priors=6)
    pooled = torch.randn(N, dim)
    priors = torch.randn(N, 6)
    delta = pred(pooled, priors)
    assert delta.shape == (N, 1)
