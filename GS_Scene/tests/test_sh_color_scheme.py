"""SH color scheme 的梯度回传单测。

验证在新的 color_scheme="sh" 路径下，梯度能够从 SHColorHead 的
`sh_dc` / `sh_rest` 输出，依次回传到：
  - SceneTokenCompressor 的 `img_feat_2d` 输入与自身参数
  - QuerySceneCrossAttention 的输入 query 及自身参数
  - SHColorHead 自身参数

不依赖 CUDA / DINOv2 / sparse_ops 等重型组件，仅使用三块关键模块做最小化
前反向闭环，确保：
  1. 物理维度约定（B, V, Hp, Wp, Cimg / N, K, D）一致；
  2. 当 rgb_encoder 未冻结时，ref_images→sh_dc 梯度链路通畅；
  3. cross-attn 即使 gate≈0，residual 路径仍保证 query 侧梯度非零。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.heads import SHColorHead, sh_num_coeffs
from models.image_encoder.scene_token_compressor import SceneTokenCompressor
from models.scene_cross_attention import QuerySceneCrossAttention


def _build_modules(
    img_dim: int = 32,
    dim: int = 16,
    sh_degree: int = 1,
    num_tokens: int = 4,
    num_views: int = 2,
) -> tuple[SceneTokenCompressor, QuerySceneCrossAttention, SHColorHead]:
    torch.manual_seed(0)
    compressor = SceneTokenCompressor(
        img_dim=img_dim,
        dim_out=dim,
        num_tokens=num_tokens,
        num_heads=2,
        num_layers=1,
        num_views=num_views,
    )
    cross_attn = QuerySceneCrossAttention(dim=dim, num_heads=2, num_layers=1)
    sh_head = SHColorHead(dim=dim, sh_degree=sh_degree, hidden_dim=32)
    return compressor, cross_attn, sh_head


def test_sh_num_coeffs_contract() -> None:
    assert sh_num_coeffs(0) == 1
    assert sh_num_coeffs(1) == 4
    assert sh_num_coeffs(3) == 16


def test_sh_head_shape_and_zero_init_rest() -> None:
    dim, N, K, D = 16, 5, 3, 2
    head = SHColorHead(dim=dim, sh_degree=D)
    feats = torch.randn(N, K, dim)
    out = head(feats)

    assert out["sh_dc"].shape == (N, K, 3)
    assert out["sh_rest"].shape == (N, K, sh_num_coeffs(D) - 1, 3)
    # 最后一层零初始化 → 初始时 sh_rest 恒为 0，防止污染 DC
    assert torch.allclose(out["sh_rest"], torch.zeros_like(out["sh_rest"]))


def _warmup_cross_attn(cross_attn: QuerySceneCrossAttention) -> None:
    """模拟 cross-attn 训练若干步后的状态。

    `QuerySceneCrossAttention` 在 v6 版本把 `attn.out_proj` 和 FFN 末层零
    初始化，同时 `attn_gate / ffn_gate` 初始为 sigmoid(-4)≈0.018。这是故意
    的冷启动保护——初始时 cross-attn ≈ identity，不污染 query。但这也意味
    着在"第 0 步"反传，scene_tokens 路径的梯度恰好等于 0。

    本单测关注的是链路是否连通（是否存在梯度通路），因此手动把这些零权重
    扰动为非零，等价于"训练了若干步之后"。
    """
    torch.manual_seed(1)
    for attn in cross_attn.layers:
        torch.nn.init.xavier_uniform_(attn.out_proj.weight)
        torch.nn.init.zeros_(attn.out_proj.bias)
    for ffn in cross_attn.ffns:
        torch.nn.init.xavier_uniform_(ffn[-1].weight)
        torch.nn.init.zeros_(ffn[-1].bias)
    with torch.no_grad():
        cross_attn.attn_gate.copy_(torch.tensor([0.0]))  # sigmoid(0)=0.5
        cross_attn.ffn_gate.copy_(torch.tensor([0.0]))


def test_sh_pipeline_cold_start_is_identity() -> None:
    """冷启动保护：cross-attn 零初始化下，fused ≡ out_feats。"""
    compressor, cross_attn, sh_head = _build_modules()
    img_feat = torch.randn(1, 2, 2, 2, 32)
    out_feats = torch.randn(4, 2, 16)
    batch_idx = torch.zeros(4, dtype=torch.long)
    scene_tokens = compressor(img_feat)
    fused = cross_attn(out_feats, scene_tokens, batch_idx)
    assert torch.allclose(fused, out_feats, atol=1e-5, rtol=1e-5)


def test_sh_pipeline_gradient_backprop() -> None:
    """img_feat → SceneTokenCompressor → QuerySceneCrossAttention → SHColorHead
    全链路反传，覆盖"首帧 RGB latent → 每帧 voxel 颜色"的关键梯度通路。

    为了绕开 cross-attn 的零初始化冷启动保护（`out_proj` / FFN 末层为 0 →
    初始时 identity），这里先对 cross-attn 做一次 warmup 扰动，模拟训练
    中期状态，只验证"结构上梯度链路连通"。
    """
    compressor, cross_attn, sh_head = _build_modules()
    _warmup_cross_attn(cross_attn)

    B, V, Hp, Wp, Cimg = 2, 2, 2, 2, 32
    N, K = 6, 3
    dim = 16

    img_feat = torch.randn(B, V, Hp, Wp, Cimg, requires_grad=True)
    out_feats = torch.randn(N, K, dim, requires_grad=True)
    batch_idx = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)

    scene_tokens = compressor(img_feat)
    assert scene_tokens.shape == (B, compressor.num_tokens, dim)

    fused = cross_attn(out_feats, scene_tokens, batch_idx)
    assert fused.shape == out_feats.shape

    sh = sh_head(fused)
    loss = sh["sh_dc"].sum() + sh["sh_rest"].sum()
    loss.backward()

    assert img_feat.grad is not None, "scene-token latent 路径应把梯度传回 img_feat"
    assert torch.isfinite(img_feat.grad).all()
    assert img_feat.grad.abs().sum().item() > 0.0

    assert out_feats.grad is not None, "cross-attn residual 应保证 query 侧非零梯度"
    assert out_feats.grad.abs().sum().item() > 0.0

    sh_dc_last = sh_head.dc_head[-1]
    assert sh_dc_last.weight.grad is not None
    assert sh_dc_last.weight.grad.abs().sum().item() > 0.0

    compressor_grad = compressor.proj_in.weight.grad
    assert compressor_grad is not None
    assert compressor_grad.abs().sum().item() > 0.0

    assert cross_attn.attn_gate.grad is not None
    assert cross_attn.attn_gate.grad.abs().item() > 0.0


def test_sh_pipeline_no_prior_dependency() -> None:
    """SH 分支不应依赖任何投影先验：

    仅以 ref_images 派生的 scene-token + 网络 query 特征即可合成 sh_dc/sh_rest，
    这里通过"只喂 img_feat 与 out_feats"即完成前向，从数据流角度验证。
    """
    compressor, cross_attn, sh_head = _build_modules()
    img_feat = torch.randn(1, 2, 2, 2, 32)
    out_feats = torch.randn(4, 2, 16)
    batch_idx = torch.zeros(4, dtype=torch.long)

    scene_tokens = compressor(img_feat)
    fused = cross_attn(out_feats, scene_tokens, batch_idx)
    sh = sh_head(fused)

    assert sh["sh_dc"].shape == (4, 2, 3)
    assert torch.isfinite(sh["sh_dc"]).all()
    assert torch.isfinite(sh["sh_rest"]).all()
