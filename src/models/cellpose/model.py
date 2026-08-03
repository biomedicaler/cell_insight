"""
Cellpose模型实现
基于Cellpose的预训练模型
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
from .vit_sam import Transformer


_MODEL_URL = "https://huggingface.co/mouseland/cellpose-sam/resolve/main/"
_MODEL_DIR_ENV = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH")
_MODEL_DIR_DEFAULT = Path.home().joinpath(".cellpose", "models")
_MODEL_DIR = Path(_MODEL_DIR_ENV) if _MODEL_DIR_ENV else _MODEL_DIR_DEFAULT
_DINO_NET_TYPES = {"dino", "dino_v3", "cpdino", "cellpose_dino"}
_DINO_MODEL_NAMES = {"cpdino", "cpdino-vitb"}
_SAM_MODEL_NAMES = {"cpsam", "cpsam_v2"}


@register_model("cellpose", "cellpose/config.yaml")
class CellposeModel(BaseModel):
    """
    Cellpose模型包装器
    用于加载和使用预训练的Cellpose模型
    """

    def __init__(self, config: dict = None):
        """初始化Cellpose模型

        Args:
            config: 模型配置字典，如果为None则从配置文件加载
        """
        if config is None:
            config = self._load_config()

        super().__init__(config)

        # 从配置中获取参数
        self.pretrained_model = config.get("pretrained_model", None)
        self.diam_mean = config.get("diam_mean", 30.0)
        device_str = config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(device_str)
        self.use_bfloat16 = config.get("use_bfloat16", True)

        # 网络类型: "vit_sam" (默认, 向后兼容), "hiera_sam" 或 "dino"
        self.net_type = str(config.get("net_type", "vit_sam")).lower()
        self.bsize = config.get("bsize", 256)

        # vit_sam / dino 共用参数
        self.backbone = config.get("backbone", "vit_l")
        self.patch_size = config.get("patch_size", 8)
        self.rdrop = config.get("rdrop", 0.4)
        self.dino_model_name = config.get(
            "dino_model_name", config.get("dino_backbone", None)
        )

        # hiera_sam 专用参数
        self.hiera_config_file = config.get("hiera_config_file", "configs/sam2.1/sam2.1_hiera_b+.yaml")
        self.hiera_checkpoint = config.get(
            "hiera_checkpoint",
            "/root/autodl-tmp/cell_insight/checkpoints/sam2.1_hiera_base_plus.pt",
        )
        self.hiera_ablation_step = config.get("hiera_ablation_step", "step1")
        self.hiera_high_res_refine = config.get("hiera_high_res_refine", True)

        # 初始化模型
        self._build_model()

        # 加载预训练权重（如果指定）
        if self.pretrained_model:
            self.pretrained_model = self._resolve_pretrained_model(
                self.pretrained_model
            )
            if os.path.exists(self.pretrained_model):
                self.load_model(self.pretrained_model)
            else:
                print(f"⚠️ 'pretrained_model' 路径未找到: {self.pretrained_model}。模型将使用随机权重。")
        else:
            print("⚠️ 未在配置中指定 'pretrained_model'。模型将使用随机权重。")

    def _is_dino_net(self) -> bool:
        return self.net_type in _DINO_NET_TYPES

    def _cache_builtin_model(self, model_name: str) -> str:
        from . import utils

        _MODEL_DIR.mkdir(parents=True, exist_ok=True)
        cached_file = os.fspath(_MODEL_DIR.joinpath(model_name))
        if not os.path.exists(cached_file):
            utils.download_url_to_file(
                _MODEL_URL + model_name,
                cached_file,
                progress=True,
            )
        return cached_file

    def _resolve_pretrained_model(self, pretrained_model: str) -> str:
        model_path = os.fspath(pretrained_model)
        if os.path.exists(model_path):
            return model_path

        model_name = os.path.basename(model_path)
        if self._is_dino_net() and model_name in _DINO_MODEL_NAMES:
            return self._cache_builtin_model(model_name)
        if self.net_type == "vit_sam" and model_name in _SAM_MODEL_NAMES:
            return self._cache_builtin_model(model_name)
        return model_path

    def _infer_dino_model_name_from_pretrained(self) -> Optional[str]:
        if not self.pretrained_model:
            return None

        pretrained_name = os.path.basename(str(self.pretrained_model)).lower()
        if pretrained_name == "cpdino-vitb" or "vitb" in pretrained_name:
            return "vitb"
        if pretrained_name == "cpdino" or "vitl" in pretrained_name:
            return "vitl"
        return None

    def _load_config(self) -> dict:
        """从配置文件加载配置

        Returns:
            dict: 配置字典
        """
        config_path = Path(__file__).parent / "config.yaml"
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _build_model(self) -> None:
        """构建模型架构"""
        if self.net_type == "hiera_sam":
            from .hiera_sam import HieraTransformer

            self.net = HieraTransformer(
                config_file=self.hiera_config_file,
                checkpoint=self.hiera_checkpoint,
                bsize=self.bsize,
                device=self.device,
                ablation_step=self.hiera_ablation_step,
                high_res_refine=self.hiera_high_res_refine,
            )
        elif self._is_dino_net():
            from .dino_v3 import DINOTransformer, normalize_dino_model_name

            inferred_dino_model_name = self._infer_dino_model_name_from_pretrained()
            dino_model_name = self.dino_model_name
            if dino_model_name is None:
                dino_model_name = inferred_dino_model_name or "vitl"
            elif inferred_dino_model_name is not None:
                configured_name = normalize_dino_model_name(dino_model_name)
                if configured_name != inferred_dino_model_name:
                    print(
                        "⚠️ dino_model_name 与 pretrained_model 不一致，"
                        f"将按 pretrained_model 使用 {inferred_dino_model_name}。"
                    )
                    dino_model_name = inferred_dino_model_name
            self.dino_model_name = normalize_dino_model_name(dino_model_name or "vitl")
            self.net = DINOTransformer(
                model_name=self.dino_model_name,
                ps=self.patch_size,
                bsize=self.bsize,
                rdrop=self.rdrop,
            )
        else:
            self.net = Transformer(
                backbone=self.backbone,
                ps=self.patch_size,
                bsize=self.bsize,
                rdrop=self.rdrop,
            )

        # 将模型移动到指定设备
        self.net = self.net.to(self.device)

        # 设置数据类型 - 暂时禁用bfloat16以避免兼容性问题
        if self.use_bfloat16 and self.device.type == "cuda":
            self.net = self.net.to(torch.bfloat16)
            if hasattr(self.net, "dtype"):
                self.net.dtype = torch.bfloat16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入图像 [B, 3, H, W]

        Returns:
            torch.Tensor: 分割输出 [B, 3, H, W] (细胞概率)
        """
        # TransformerMP 返回 (output, features)
        output, _ = self.net(x)
        return output

    def get_model_info(self) -> dict:
        """获取模型信息

        Returns:
            dict: 模型信息字典
        """
        info = super().get_model_info()
        info.update(
            {
                "pretrained_model": self.pretrained_model,
                "diam_mean": self.diam_mean,
                "use_bfloat16": self.use_bfloat16,
                "net_type": self.net_type,
                "bsize": self.bsize,
            }
        )
        if self.net_type == "hiera_sam":
            info.update({
                "hiera_config_file": self.hiera_config_file,
                "hiera_checkpoint": self.hiera_checkpoint,
                "hiera_ablation_step": self.hiera_ablation_step,
                "hiera_high_res_refine": self.hiera_high_res_refine,
            })
        elif self._is_dino_net():
            info.update({
                "dino_model_name": self.dino_model_name,
                "patch_size": self.patch_size,
                "rdrop": self.rdrop,
            })
        else:
            info.update({
                "backbone": self.backbone,
                "patch_size": self.patch_size,
                "rdrop": self.rdrop,
            })
        return info

    def load_model(self, model_path: str) -> None:
        """加载模型权重

        Args:
            model_path: 模型文件路径
        """
        if os.path.exists(model_path):
            try:
                # 使用 TransformerMP 的加载方法
                self.net.load_model(model_path, device=self.device, strict=False)
                print(f"✅ 模型权重加载成功: {model_path}")
            except Exception as e:
                # 如果失败，尝试标准加载方法
                try:
                    checkpoint = torch.load(model_path, map_location=self.device)
                    if "model_state_dict" in checkpoint:
                        self.net.load_state_dict(checkpoint["model_state_dict"])
                    else:
                        self.net.load_state_dict(checkpoint)
                    print(f"✅ 模型权重加载成功: {model_path}")
                except Exception as e2:
                    print(f"❌ 模型权重加载失败: {e2}")
        else:
            print(f"⚠️ 模型文件不存在: {model_path}")

    def save_model(self, model_path: str) -> None:
        """保存模型权重

        Args:
            model_path: 保存路径
        """
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        try:
            # 使用 TransformerMP 的保存方法
            self.net.save_model(model_path)
            print(f"✅ 模型权重保存成功: {model_path}")
        except Exception as e:
            # 如果失败，使用标准保存方法
            try:
                torch.save(
                    {
                        "model_state_dict": self.net.state_dict(),
                        "config": self.config,
                    },
                    model_path,
                )
                print(f"✅ 模型权重保存成功: {model_path}")
            except Exception as e2:
                print(f"❌ 模型权重保存失败: {e2}")


def create_cellpose_model(config: dict = None) -> CellposeModel:
    """创建Cellpose模型

    Args:
        config: 模型配置，如果为None则从配置文件加载

    Returns:
        CellposeModel: 模型实例
    """
    return CellposeModel(config)
