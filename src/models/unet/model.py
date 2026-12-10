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
from .unet_cnnnet import UNetCNNNet


@register_model("unet", "unet/config.yaml")
class UnetModel(BaseModel):
    """
    unet模型包装器
    用于加载和使用unet模型
    """

    def __init__(self, config: Dict[str, Any]=None):
        from ...utils.config import code_defaults, merge_configs
        config = merge_configs(config or {}, code_defaults("unet")["model"])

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
            if self._is_unet_cnnnet():
                self._load_cnnnet_encoder_pretrained(str(self.pretrained_model))
            else:
                self.load_model(str(self.pretrained_model))

    def _architecture_name(self) -> str:
        return str(self.config.get("architecture", "unet")).strip().lower()

    def _is_unet_cnnnet(self) -> bool:
        return self._architecture_name() in ("unet_cnnnet", "cnnnet_unet")

    def _load_cnnnet_encoder_pretrained(self, weight_path):
        from ...training.weight_loading import extract_state_dict
        checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
        state_dict = extract_state_dict(checkpoint)
        clean_state_dict = {k.removeprefix("module."): v for k,v in state_dict.items()}
        clean_state_dict = self._adapt_cnnnet_input_channels(clean_state_dict)
        self.model.load_encoder_state_dict(clean_state_dict, strict=False)

    def _adapt_cnnnet_input_channels(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """将单通道 CNNNet encoder 的首个卷积权重扩展到当前输入通道数。"""
        if self.n_channels == 1 or not isinstance(self.model, UNetCNNNet):
            return state_dict

        encoder_state = self.model.encoder.state_dict()
        adapted_state = dict(state_dict)
        adapted_key = None

        for key, value in list(adapted_state.items()):
            local_key = self._cnnnet_encoder_local_key(key)
            if local_key is None or local_key not in encoder_state:
                continue

            target = encoder_state[local_key]
            if (
                isinstance(value, torch.Tensor)
                and value.ndim == 4
                and target.ndim == 4
                and value.shape[1] == 1
                and target.shape[1] == self.n_channels
                and value.shape[0] == target.shape[0]
                and value.shape[2:] == target.shape[2:]
            ):
                adapted_state[key] = value.repeat(1, self.n_channels, 1, 1) / float(self.n_channels)
                adapted_key = local_key
                break

        if adapted_key is None:
            print(
                f"⚠️ UNetCNNNet: 未找到可从 1 通道扩展到 {self.n_channels} 通道的 encoder 首层卷积。"
            )
            return adapted_state

        # strict=False 仍会因 shape mismatch 报错；保留首层卷积兼容，丢弃其它不匹配输入层参数。
        for key, value in list(adapted_state.items()):
            local_key = self._cnnnet_encoder_local_key(key)
            if local_key is None or local_key not in encoder_state:
                continue
            target = encoder_state[local_key]
            if isinstance(value, torch.Tensor) and value.shape != target.shape:
                adapted_state.pop(key)

        print(
            f"✅ UNetCNNNet: encoder 首层卷积已从 1 通道扩展到 {self.n_channels} 通道: {adapted_key}"
        )
        return adapted_state

    @staticmethod
    def _cnnnet_encoder_local_key(key: str) -> Optional[str]:
        for prefix in ("model.encoder.", "encoder."):
            if key.startswith(prefix):
                return key[len(prefix):]
        return None

    def _load_config(self) -> dict:
        from ...utils.config import code_defaults
        return code_defaults("unet")["model"]

    def _build_model(self):
        if self._architecture_name() not in ("unet", "unet_cnnnet", "cnnnet_unet"):
            raise ValueError(f"Unsupported UNet architecture: {self._architecture_name()}")
        if self._is_unet_cnnnet():
            depths = self.config.get("depths", [32, 64, 128, 256])
            if depths is not None and not isinstance(depths, list):
                depths = list(depths)
            sz = int(self.config.get("cnn_encoder_sz", self.config.get("sz", 3)))
            residual_on = bool(
                self.config.get("cnn_residual_on", self.config.get("residual_on", True))
            )
            self.model = UNetCNNNet(
                in_chans=self.n_channels,
                n_classes=self.n_classes,
                depths=depths,
                bilinear=self.bilinear,
                sz=sz,
                residual_on=residual_on,
            ).to(self.device)
        else:
            self.model = UNet(
                n_channels=self.n_channels,
                n_classes=self.n_classes,
                bilinear=self.bilinear
            ).to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.model(x)
        return output



    def get_model_info(self):
        info = super().get_model_info()
        info.update(
            {
                "architecture": self._architecture_name(),
                "n_channels": self.n_channels,
                "n_classes": self.n_classes,
                "bilinear": self.bilinear,
                "device": str(self.device),
            }
        )
        return info
    
    def load_model(self, model_path):
        from ...training.weight_loading import load_model_weights
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        return load_model_weights(self, checkpoint, strict=True)

    def save_model(self, model_path):
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": self.state_dict(), "config": self.config}, path)


def create_unet_model(config: dict = None):
    """
    Args:
        config: 模型配置，如果为None则从配置文件加载

    Returns:
        模型实例
    """
    return UnetModel(config)