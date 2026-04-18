"""位置编码函数式接口。

[Math] Frequency Encoding functions (Functional)
提供位置编码的函数式接口（无状态函数）。
"""

from typing import Optional

import torch

try:
    from ..models.blocks import SinusoidalPositionalEncoding
except ImportError:
    from models.blocks import SinusoidalPositionalEncoding


def get_positional_encoding(
    coords: torch.Tensor,
    num_freqs: int = 10,
    include_input: bool = True,
    min_freq_log2: int = 0,
    max_freq_log2: Optional[int] = None,
    log_sampling: bool = True,
) -> torch.Tensor:
    """获取位置编码（函数式接口）。

    使用 SinusoidalPositionalEncoding（NeRF-style PE）进行编码。

    Args:
        coords: 输入坐标 [N, 3] 或 [..., 3]。
        num_freqs: 频率数量，默认 10。
        include_input: 是否包含原始输入，默认 True。
        min_freq_log2: 最小频率的对数（以2为底），默认 0。
        max_freq_log2: 最大频率的对数（以2为底），默认 num_freqs - 1.0。
        log_sampling: 是否使用对数采样，默认 True。

    Returns:
        编码后的特征。
    """
    encoder = SinusoidalPositionalEncoding(
        input_dim=coords.shape[-1],
        num_freqs=num_freqs,
        min_freq_log2=min_freq_log2,
        max_freq_log2=max_freq_log2,
        include_input=include_input,
        log_sampling=log_sampling,
    ).to(coords.device)
    return encoder(coords)
