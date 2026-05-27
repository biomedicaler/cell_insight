"""MAE-UNet 模型封装"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

from ..base_model import BaseModel
from ..registry import register_model
from .architecture import MAEUNet


@register_model("mae_unet", "mae_unet/config.yaml")
class MaeUnetModel(BaseModel):
    """残差 U-Net + bottleneck style + patch MAE；预训练阶段重建像素。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        if config is None:
            config = self._load_config()
        super().__init__(config)

        self.n_channels = self.config.get("n_channels", 3)
        self.out_channels = self.config.get("out_channels", self.n_channels)
        self.bilinear = self.config.get("bilinear", True)
        self.style_dim = self.config.get("style_dim", 256)
        self.img_size = int(self.config.get("img_size", 256))
        self.patch_size = int(self.config.get("patch_size", 16))
        self.mask_ratio = float(self.config.get("mask_ratio", 0.25))
        self.reconstruction_target_first_channel_only = bool(
            self.config.get("reconstruction_target_first_channel_only", False)
        )

        device_str = self.config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(device_str)
        self.pretrained_model = self.config.get("pretrained_model", None)

        self._build_model()

        if self.pretrained_model and os.path.exists(self.pretrained_model):
            self.load_model(self.pretrained_model)
        elif self.pretrained_model:
            print(f"⚠️ pretrained_model 路径不存在: {self.pretrained_model}，使用随机初始化。")

    def _load_config(self) -> dict:
        config_path = Path(__file__).parent / "config.yaml"
        with open(config_path, "r", encoding="utf-8") as f:
            full = yaml.safe_load(f)
        return full.get("model", full) if isinstance(full, dict) else {}

    def _build_model(self) -> None:
        self.model = MAEUNet(
            n_channels=self.n_channels,
            out_channels=self.out_channels,
            bilinear=self.bilinear,
            style_dim=self.style_dim,
            img_size=self.img_size,
            patch_size=self.patch_size,
            mask_ratio=self.mask_ratio,
        ).to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """整图前向（无遮挡），用于推理或下游微调。"""
        return self.model(x)

    def forward_mae(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """随机 patch 遮挡并重建，用于 MAE 预训练。"""
        return self.model.forward_mae(x)

    def get_model_info(self) -> dict:
        info = super().get_model_info()
        info.update(
            {
                "n_channels": self.n_channels,
                "out_channels": self.out_channels,
                "bilinear": self.bilinear,
                "style_dim": self.style_dim,
                "img_size": self.img_size,
                "patch_size": self.patch_size,
                "mask_ratio": self.mask_ratio,
                "reconstruction_target_first_channel_only": self.reconstruction_target_first_channel_only,
                "device": str(self.device),
            }
        )
        return info

    def load_model(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            print(f"⚠️ 模型文件不存在: {model_path}")
            return
        try:
            ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            if state_dict and any(k.startswith("model.") for k in state_dict.keys()):
                state_dict = {
                    k[6:] if k.startswith("model.") else k: v
                    for k, v in state_dict.items()
                }
            self.model.load_state_dict(state_dict, strict=False)
            print(f"✅ MAE-UNet 权重加载成功: {model_path}")
        except Exception as e:
            print(f"❌ MAE-UNet 权重加载失败: {e}")

    def save_model(self, model_path: str) -> None:
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        try:
            torch.save(
                {
                    "model_state_dict": self.model.state_dict(),
                    "config": self.config,
                },
                model_path,
            )
            print(f"✅ MAE-UNet 权重已保存: {model_path}")
        except Exception as e:
            print(f"❌ MAE-UNet 权重保存失败: {e}")


def create_mae_unet_model(config: Optional[dict] = None):
    return MaeUnetModel(config)
