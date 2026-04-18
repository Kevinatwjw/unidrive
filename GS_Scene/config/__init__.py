"""强类型配置模块。

提供 ModelConfig、DatasetConfig、TrainerConfig、AppConfig 及 load_config。
"""

from .config import (
    AppConfig,
    DatasetConfig,
    LossConfigDict,
    MaskingConfig,
    ModelConfig,
    RenderRecipeConfig,
    StructRecipeConfig,
    TemporalRecipeConfig,
    TrainerConfig,
    app_config_from_flat_dict,
    load_config,
    normalize_amp_dtype,
)

__all__ = [
    "AppConfig",
    "DatasetConfig",
    "LossConfigDict",
    "MaskingConfig",
    "ModelConfig",
    "RenderRecipeConfig",
    "StructRecipeConfig",
    "TemporalRecipeConfig",
    "TrainerConfig",
    "app_config_from_flat_dict",
    "load_config",
    "normalize_amp_dtype",
]
