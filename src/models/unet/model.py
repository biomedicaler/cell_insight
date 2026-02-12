"""
unet模型实现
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
from .architecture import UNet


@register_model("unet", "unet/config.yaml")
class UnetModel(BaseModel):
    """
    unet模型包装器
    用于加载和使用unet模型
    """

    def __init__(self, config: Dict[str, Any]=None):
        if config is None:
            config = self._load_config()

        super().__init__(config)

        self.n_channels = self.config.get("n_channels", 3)
        self.n_classes = self.config.get("n_classes", 1)
        self.bilinear = self.config.get("bilinear", False)
        self.pretrained_model = self.config.get("pretrained_model", None)
        device_str = self.config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(device_str)
        
        self._build_model()

        if self.pretrained_model:
            if os.path.exists(self.pretrained_model):
                self.load_model(self.pretrained_model)
            else:
                print(f"⚠️ 'pretrained_model' 路径未找到: {self.pretrained_model}。模型将使用随机权重。")
        else:
            print("⚠️ 未在配置中指定 'pretrained_model'。模型将使用随机权重。")

    def _load_config(self) -> dict:
        config_path = Path(__file__).parent / "config.yaml"
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _build_model(self):
        self.model = UNet(
            n_channels=self.n_channels,
            n_classes=self.n_classes,
            bilinear=self.bilinear
        ).to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.model(x)
        return output

    def predict():
        return self.forward(x)

    def get_model_info(self):
        info = super().get_model_info()
        info.update(
            {
                "n_channels": self.n_channels,
                "n_classes": self.n_classes,
                "bilinear": self.bilinear,
                "device": str(self.device),
            }
        )
        return info
    
    def load_model(self, model_path: str):
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                
                # 获取要加载的state_dict
                # 优先使用checkpoint格式中的model_state_dict，否则直接使用整个checkpoint
                if "model_state_dict" in checkpoint:
                    state_dict = checkpoint["model_state_dict"]
                else:
                    state_dict = checkpoint
                
                # 处理键名：如果checkpoint保存的是UnetModel的state_dict（有"model."前缀），
                # 需要去掉"model."前缀以匹配UNet的键名
                if state_dict and any(key.startswith("model.") for key in state_dict.keys()):
                    # 去掉"model."前缀
                    new_state_dict = {}
                    for key, value in state_dict.items():
                        if key.startswith("model."):
                            new_key = key[6:]  # 去掉"model."前缀（6个字符）
                            new_state_dict[new_key] = value
                        else:
                            new_state_dict[key] = value
                    state_dict = new_state_dict
                
                # 加载到self.model（UNet实例）
                self.model.load_state_dict(state_dict, strict=False)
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


def create_unet_model(config: dict = None):
    """
    Args:
        config: 模型配置，如果为None则从配置文件加载

    Returns:
        模型实例
    """
    return UnetModel(config)