#!/usr/bin/env python3
"""从 VGGT-1B 完整 checkpoint 中提取 Aggregator 权重。

用法:
    python scripts/extract_vggt_aggregator.py \
        --input  ckpt/vggt/model.pt \
        --output ckpt/vggt/vggt_aggregator.pt

提取后的文件约 2.4GB（原文件 ~4GB），仅包含 RGBEncoder 所需的:
- patch_embed (DINOv2 backbone)
- frame_blocks (24层 alternating frame attention)
- global_blocks (24层 alternating global attention)
- camera_token, register_token
"""

import argparse
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description="Extract VGGT aggregator weights")
    parser.add_argument(
        "--input", type=str, required=True,
        help="Path to full VGGT model.pt (~4GB)",
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Path to save extracted aggregator weights (~2.4GB)",
    )
    args = parser.parse_args()

    src = Path(args.input)
    dst = Path(args.output)

    if not src.is_file():
        print(f"Error: input file not found: {src}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading VGGT checkpoint: {src}")
    state_dict = torch.load(str(src), map_location="cpu", weights_only=True)

    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]

    prefix = "aggregator."
    agg_state = {}
    skipped = 0
    for k, v in state_dict.items():
        if k.startswith(prefix):
            agg_state[k[len(prefix):]] = v
        else:
            skipped += 1

    if not agg_state:
        print("Warning: no 'aggregator.' prefix found. Saving full state_dict.", file=sys.stderr)
        agg_state = state_dict

    n_params = sum(v.numel() for v in agg_state.values())
    print(f"Extracted {len(agg_state)} aggregator keys ({n_params:,} parameters)")
    print(f"Skipped {skipped} non-aggregator keys (heads, etc.)")

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agg_state, str(dst))

    size_mb = dst.stat().st_size / (1024 * 1024)
    print(f"Saved to: {dst} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
