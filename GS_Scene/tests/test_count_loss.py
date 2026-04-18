"""L_count loss unit tests (simplified LossConfig API)."""

from __future__ import annotations

import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from losses.criterion import Occ2GaussianCriterion, LossConfig


def _make_criterion(
    count_sparse: float = 0.1,
    count_target: float = 0.1,
    count_keep_ratio_target: float = 0.3,
) -> Occ2GaussianCriterion:
    cfg = LossConfig(
        count_sparse=count_sparse,
        count_target=count_target,
        count_keep_ratio_target=count_keep_ratio_target,
    )
    return Occ2GaussianCriterion(cfg)


def test_count_sparse_loss_present() -> None:
    criterion = _make_criterion(count_sparse=0.1, count_target=0.0)
    pred = {"keep_ratio": torch.tensor([0.3, 0.4, 0.5])}
    items, weights, diag = criterion._compute_count_losses(pred)
    assert "count_sparse" in items
    assert abs(items["count_sparse"].item() - 0.4) < 1e-5
    assert "count_target" not in items


def test_count_target_loss_present() -> None:
    criterion = _make_criterion(count_sparse=0.0, count_target=0.2)
    pred = {"keep_ratio": torch.tensor([0.5, 0.5])}
    items, weights, diag = criterion._compute_count_losses(pred)
    assert "count_target" in items
    assert abs(items["count_target"].item() - 0.2) < 1e-5


def test_count_losses_skip_when_absent() -> None:
    criterion = _make_criterion(count_sparse=0.1, count_target=0.1)
    items, weights, diag = criterion._compute_count_losses({})
    assert len(items) == 0


def test_warmup_scale() -> None:
    cfg = LossConfig(count_warmup_epochs=10)
    criterion = Occ2GaussianCriterion(cfg)
    assert criterion.count_warmup_scale(0) == 0.0
    assert abs(criterion.count_warmup_scale(5) - 0.5) < 1e-5
    assert criterion.count_warmup_scale(10) == 1.0
    assert criterion.count_warmup_scale(20) == 1.0
