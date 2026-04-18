"""Train-time debug hook utilities."""
from __future__ import annotations

import os
from typing import Dict, List

import torch
from torchvision.utils import save_image


def run_debug_hook(
    batch: Dict[str, torch.Tensor],
    outputs: Dict[str, torch.Tensor],
    render_inputs: List[Dict[str, torch.Tensor]],
    step: int,
    out_dir: str,
    tb_logger: "TensorboardLogger",
    cams: List[str],
) -> None:
    """
    Train-time debug hook: dump current batch outputs for quick inspection.
    """

    def _sanitize_name(name: str) -> str:
        return str(name).replace(os.sep, "_").replace(" ", "_")

    token0 = None
    if "token" in batch:
        token_val = batch["token"]
        if isinstance(token_val, (list, tuple)):
            token_val = token_val[0] if token_val else None
        if isinstance(token_val, (list, tuple)):
            token0 = token_val[0] if token_val else None
        else:
            token0 = token_val

    step_dir = os.path.join(out_dir, f"step_{step:08d}")

    os.makedirs(step_dir, exist_ok=True)
    for sub in ("gt", "render", "diff"):
        os.makedirs(os.path.join(step_dir, sub), exist_ok=True)

    gt = batch["gt_image"][0, 0].clamp(0, 1).detach().cpu()  # [V, 3, H, W]
    pred = outputs["render_images"][0].clamp(0, 1).detach().cpu()
    diff = (gt - pred).abs()
    V = gt.shape[0]
    for v in range(V):
        cam = cams[v]
        save_image(gt[v : v + 1], os.path.join(step_dir, "gt", f"{cam}.png"))
        save_image(pred[v : v + 1], os.path.join(step_dir, "render", f"{cam}.png"))
        save_image(diff[v : v + 1], os.path.join(step_dir, "diff", f"{cam}.png"))

    if render_inputs:
        ri = render_inputs[0]
        pt_data = {k: v.detach().cpu() for k, v in ri.items() if isinstance(v, torch.Tensor)}
        if token0 is not None:
            pt_name = f"{_sanitize_name(token0)}.pt"
        else:
            pt_name = "sample0_frame0.pt"
        torch.save(pt_data, os.path.join(step_dir, pt_name))

    if tb_logger.writer is not None:
        for v in range(V):
            cam = cams[v]
            tb_logger.writer.add_image(f"debug/gt/{cam}", gt[v], step)
            tb_logger.writer.add_image(f"debug/render/{cam}", pred[v], step)
            tb_logger.writer.add_image(f"debug/diff/{cam}", diff[v], step)
