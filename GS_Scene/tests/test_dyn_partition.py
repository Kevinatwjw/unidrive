"""_dyn_partition 单测。"""

from __future__ import annotations

import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.scene_assembly import _dyn_partition


def test_all_static() -> None:
    dyn_flag = torch.full((10,), 0.1)
    static_mask, dynamic_mask = _dyn_partition(dyn_flag, tau_hi=0.6, tau_lo=0.4)
    assert static_mask.all()
    assert not dynamic_mask.any()


def test_all_dynamic() -> None:
    dyn_flag = torch.full((10,), 0.9)
    static_mask, dynamic_mask = _dyn_partition(dyn_flag, tau_hi=0.6, tau_lo=0.4)
    assert dynamic_mask.all()
    assert not static_mask.any()


def test_mixed_partition() -> None:
    dyn_flag = torch.cat([torch.full((5,), 0.8), torch.full((5,), 0.2)])
    static_mask, dynamic_mask = _dyn_partition(dyn_flag, tau_hi=0.6, tau_lo=0.4)
    assert dynamic_mask.sum().item() == 5
    assert static_mask.sum().item() == 5


def test_uncertain_region_goes_to_static() -> None:
    """模糊区 (tau_lo, tau_hi) 归入静态。"""
    dyn_flag = torch.full((10,), 0.5)
    static_mask, dynamic_mask = _dyn_partition(dyn_flag, tau_hi=0.6, tau_lo=0.4)
    assert static_mask.all()
    assert not dynamic_mask.any()


def test_tau_boundary() -> None:
    """dyn_prob == tau_hi → dynamic; dyn_prob == tau_lo → static."""
    dyn_flag = torch.tensor([0.6, 0.4])
    static_mask, dynamic_mask = _dyn_partition(dyn_flag, tau_hi=0.6, tau_lo=0.4)
    assert dynamic_mask[0].item()
    assert static_mask[1].item()


def test_empty_input() -> None:
    dyn_flag = torch.empty(0)
    static_mask, dynamic_mask = _dyn_partition(dyn_flag, tau_hi=0.6, tau_lo=0.4)
    assert static_mask.shape[0] == 0
    assert dynamic_mask.shape[0] == 0
