"""
模型模块 - 自动依赖注入版本
"""

# 导入自动发现模块（但不自动执行）
from . import auto_discovery

# 导入基础类
from .base_model import BaseModel

# 导入注册系统
from .registry import ModelRegistry, register_model, register_pipeline

# 导入自动工厂
from .auto_factory import (
    AutoModelFactory,
    factory,
    list_models,
    list_pipelines,
    create_model,
    create_pipeline,
    create_model_with_pipeline,
    get_model_info,
    discover_models,
)

# 延迟导入各个模型（避免循环导入问题）
# from .transformer_mp import TransformerMP
# from .cellpose import CellposeModel
# from .attention_unet import AttentionUNet

# 导入Pipeline
from ..pipeline import *

__all__ = [
    # 基础类
    "BaseModel",
    "BasePipeline",
    # 注册系统
    "ModelRegistry",
    "register_model",
    "register_pipeline",
    # 自动工厂
    "AutoModelFactory",
    "factory",
    "list_models",
    "list_pipelines",
    "create_model",
    "create_pipeline",
    "create_model_with_pipeline",
    "get_model_info",
    "discover_models",
    # 模型类
    "TransformerMP",
    "CellposeModel",
    "AttentionUNet",
    # Pipeline类
    "SegmentationPipeline",
    "CellposePipeline",
    # "AttentionUNetPipeline",  # 已删除
]
