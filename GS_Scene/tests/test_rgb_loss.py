"""RGB reconstruction loss unit tests."""

from __future__ import annotations

import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from losses.rgb_loss import RGBReconstructionLoss


def test_rgb_loss_only_emits_main_photometric_path() -> None:
    loss_fn = RGBReconstructionLoss(
        lambda_l1=1.0,
        lambda_ssim=0.0,
        lambda_lpips=0.0,
    )
    pred = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    gt = torch.ones((1, 3, 4, 4), dtype=torch.float32)
    mask = torch.ones((1, 1, 4, 4), dtype=torch.float32)

    bundle = loss_fn(pred, gt, mask=mask, use_lpips=False)

    assert set(bundle.raw_items) == {"photo"}
    assert set(bundle.weighted_items) == {"photo"}
    assert {"l1", "ssim", "lpips", "fidelity"} <= set(bundle.diagnostics)
    assert bundle.raw_items["photo"].item() == pytest.approx(1.0)
    assert bundle.weighted_items["photo"].item() == pytest.approx(1.0)
    assert bundle.diagnostics["l1"].item() == pytest.approx(1.0)
    assert bundle.diagnostics["lpips"].item() == pytest.approx(0.0)

    forbidden = {"luma", "chroma", "anchor", "anchor_l1", "anchor_ssim"}
    assert forbidden.isdisjoint(bundle.raw_items)
    assert forbidden.isdisjoint(bundle.weighted_items)
    assert forbidden.isdisjoint(bundle.diagnostics)


def test_rgb_loss_respects_empty_mask() -> None:
    loss_fn = RGBReconstructionLoss()
    pred = torch.rand((1, 3, 4, 4), dtype=torch.float32)
    gt = torch.rand((1, 3, 4, 4), dtype=torch.float32)
    mask = torch.zeros((1, 1, 4, 4), dtype=torch.float32)

    bundle = loss_fn(pred, gt, mask=mask, use_lpips=False)

    assert bundle.total.item() == pytest.approx(0.0)
    assert bundle.raw_items["photo"].item() == pytest.approx(0.0)
    assert bundle.diagnostics["fidelity"].item() == pytest.approx(0.0)
