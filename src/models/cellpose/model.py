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
from .transformer_mp import TransformerMP, create_transformer_mp_model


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

        # TransformerMP 模型参数
        self.backbone = config.get("backbone", "vit_l")
        self.patch_size = config.get("patch_size", 8)
        self.bsize = config.get("bsize", 256)
        self.rdrop = config.get("rdrop", 0.4)

        # 初始化模型
        self._build_model()

        # 加载预训练权重（如果指定）
        if self.pretrained_model:
            if os.path.exists(self.pretrained_model):
                self.load_model(self.pretrained_model)
            else:
                print(f"⚠️ 'pretrained_model' 路径未找到: {self.pretrained_model}。模型将使用随机权重。")
        else:
            print("⚠️ 未在配置中指定 'pretrained_model'。模型将使用随机权重。")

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
        # 使用 TransformerMP 作为真正的 Cellpose 模型
        self.net = create_transformer_mp_model(
            backbone=self.backbone,
            ps=self.patch_size,
            bsize=self.bsize,
            rdrop=self.rdrop,
        )

        # 将模型移动到指定设备
        self.net = self.net.to(self.device)

        # 设置数据类型 - 暂时禁用bfloat16以避免兼容性问题
        # if self.use_bfloat16 and self.device.type == "cuda":
        #     self.net = self.net.to(torch.bfloat16)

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
                "backbone": self.backbone,
                "patch_size": self.patch_size,
                "bsize": self.bsize,
                "rdrop": self.rdrop,
            }
        )
        return info

    def load_model(self, model_path: str) -> None:
        """加载模型权重

        Args:
            model_path: 模型文件路径
        """
        if os.path.exists(model_path):
            try:
                # 使用 TransformerMP 的加载方法
                self.net.load_model(model_path, multigpu=False, strict=False)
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
