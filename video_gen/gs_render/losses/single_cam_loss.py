"""
此文件已弃用 (Deprecated)

Stage 1 (Feed-Forward 3DGS) 使用 MultiCamLoss 进行单帧渲染监督。
时序自监督逻辑（Warping/Reprojection）已被移除。

如果您看到此文件被引用，请检查并更新对应的 import 语句。
"""


class SingleCamLoss:
    """占位类，防止旧代码 import 报错"""
    def __init__(self, cfg, rank):
        raise NotImplementedError(
            "SingleCamLoss 已弃用。请使用 MultiCamLoss 进行 Feed-Forward 3DGS 训练。"
        )
    
    def forward(self):
        raise NotImplementedError(
            "SingleCamLoss 已弃用。请使用 MultiCamLoss 进行 Feed-Forward 3DGS 训练。"
        )
