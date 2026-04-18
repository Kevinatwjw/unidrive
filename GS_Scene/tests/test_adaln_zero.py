import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.blocks import AdaLNZero


def test_adaln_zero_identity_init() -> None:
    torch.manual_seed(0)
    dim = 8
    cond_dim = 8
    n, k = 3, 4

    layer = AdaLNZero(dim=dim, cond_dim=cond_dim)
    x = torch.randn(n, k, dim)
    cond = torch.randn(n, cond_dim)

    x_mod, gate = layer(x, cond)
    ref_norm = torch.nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    assert torch.allclose(gate, torch.zeros_like(gate))
    assert torch.allclose(x_mod, ref_norm(x), atol=1e-6, rtol=1e-6)

    sublayer_out = x_mod * 2.0
    residual = x + gate * sublayer_out
    assert torch.allclose(residual, x, atol=1e-6, rtol=1e-6)
