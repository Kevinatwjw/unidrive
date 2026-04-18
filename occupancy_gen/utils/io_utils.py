"""Small IO helpers to reduce duplicated np.load patterns."""

from __future__ import annotations

from typing import Any

import numpy as np


def load_npz_key(path: str, key: str, allow_pickle: bool = True) -> Any:
    """Load `key` from a .npz file with robust numpy compatibility options."""
    data = np.load(open(path, "rb"), encoding="bytes", allow_pickle=allow_pickle)
    return data[key]


def load_bev_map(layout_path: str) -> np.ndarray:
    """Load nuScenes BEV vector map stored in .npz under key 'bev_map'."""
    return load_npz_key(layout_path, "bev_map")

