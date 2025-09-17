"""
deeplab模型实现
"""

import torch
import torch.nn as nn
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import os

from ..base_model import BaseModel
from ..registry import register_model
from .architecture import get_deeplabv3plus_hrnet


@register_model("deeplab", "deeplab/config.yaml")
class DeeplabModel(BaseModel):
    """
    deeplab模型包装器
    用于加载和使用deeplab模型
    """

    def __init__(self, config: Dict[str, Any]=None):
        if config is None:
            config = self._load_config()

        super().__init__(config)

        self.num_classes = self.config.get("num_classes", 1)
        self.backbone = self.config.get("backbone", "hrnetv2_32")
        self.pretrained = self.config.get("pretrained", False)
        device_str = self.config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(device_str)
        
        self._build_model()

    def _load_config(self) -> dict:
        config_path = Path(__file__).parent / "config.yaml"
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _build_model(self):
        self.model = get_deeplabv3plus_hrnet(num_classes=self.num_classes, 
                            backbone_cfg=self.backbone, 
                            pretrained_backbone=self.pretrained).to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.model(x)
        return output

    def predict():
        return self.forward(x)

    def get_model_info(self):
        info = super().get_model_info()
        info.update(
            {
                "num_classes": self.num_classes,
                "backbone": self.backbone,
                "pretrained": self.pretrained,
                "device": str(self.device),
            }
        )
        return info
    
    def load_model(self, model_path: str):
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                if "model_state_dict" in checkpoint:
                    self.model.load_state_dict(checkpoint["model_state_dict"])
                else:
                    self.model.load_state_dict(checkpoint)
                print(f"✅ 模型权重加载成功: {model_path}")
            except Exception as e2:
                print(f"❌ 模型权重加载失败: {e2}")
        else:
            print(f"⚠️ 模型文件不存在: {model_path}")

    def save_model(self, model_path: str) -> None:
        """保存模型权重"""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        try:
            torch.save(
                {
                    "model_state_dict": self.model.state_dict(),
                    "config": self.config,
                },
                model_path,
            )
            print(f"✅ 模型权重保存成功: {model_path}")
        except Exception as e2:
            print(f"❌ 模型权重保存失败: {e2}")


def create_deeplab_model(config: dict = None):
    """
    Args:
        config: 模型配置，如果为None则从配置文件加载

    Returns:
        模型实例
    """
    return DeeplabModel(config)