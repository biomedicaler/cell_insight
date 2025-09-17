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


@register_model("cellprob", "cellprob/config.yaml")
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
        self.pretrained_model = config.get("pretrained_model", "cpsam")
        self.diam_mean = config.get("diam_mean", 30.0)
        device_str = config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(device_str)
        self.use_bfloat16 = config.get("use_bfloat16", True)

        # TransformerMP 模型参数
        self.backbone = config.get("backbone", "vit_b")
        self.patch_size = config.get("patch_size", 8)
        self.bsize = config.get("bsize", 256)
        self.rdrop = config.get("rdrop", 0.4)

        # 初始化模型
        self._build_model()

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
            torch.Tensor: 分割输出 [B, 1, H, W] (细胞概率)
        """
        # TransformerMP 返回 (output, features)
        output, _ = self.net(x)
        return output

    def predict(
        self,
        x: np.ndarray,
        batch_size: int = 8,
        channels: Optional[List[int]] = None,
        channel_axis: Optional[int] = None,
        normalize: bool = True,
        invert: bool = False,
        rescale: Optional[float] = None,
        diameter: Optional[float] = None,
        flow_threshold: float = 0.4,
        cellprob_threshold: float = 0.0,
        do_3D: bool = False,
        anisotropy: Optional[float] = None,
        stitch_threshold: float = 0.0,
        min_size: int = 15,
        augment: bool = False,
        tile_overlap: float = 0.1,
        bsize: int = 224,
        progress: Optional[object] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        分割图像列表（推理方法）

        Args:
            x: 输入图像数组或图像列表
            batch_size: 批处理大小
            channels: 通道列表
            channel_axis: 通道轴
            normalize: 是否归一化
            invert: 是否反转
            rescale: 重缩放因子
            diameter: 细胞直径
            flow_threshold: 流场阈值
            cellprob_threshold: 细胞概率阈值
            do_3D: 是否3D处理
            anisotropy: 各向异性
            stitch_threshold: 拼接阈值
            min_size: 最小尺寸
            augment: 是否数据增强
            tile_overlap: 瓦片重叠
            bsize: 块大小
            progress: 进度条

        Returns:
            tuple: (masks, flows, styles) 分割掩码、流场、样式
        """
        if isinstance(x, list):
            images = x
        else:
            images = [x]

        masks = []
        flows = []
        styles = []

        # 设置模型为评估模式
        self.net.eval()

        for img in images:
            # 预处理图像
            if isinstance(img, np.ndarray):
                # 确保图像是3通道的
                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)  # [H, W, 3]
                elif img.ndim == 3 and img.shape[-1] == 1:
                    img = np.repeat(img, 3, axis=-1)  # [H, W, 3]

                # 转换为tensor并调整尺寸
                img_tensor = torch.from_numpy(img).float()
                img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]

                # 调整到模型期望的尺寸
                if img_tensor.shape[-2:] != (self.bsize, self.bsize):
                    img_tensor = torch.nn.functional.interpolate(
                        img_tensor,
                        size=(self.bsize, self.bsize),
                        mode="bilinear",
                        align_corners=False,
                    )

                # 移动到设备
                img_tensor = img_tensor.to(self.device)

                # 前向传播
                with torch.no_grad():
                    output, features = self.net(img_tensor)

                    # 应用sigmoid激活得到细胞概率
                    cell_prob = torch.sigmoid(output)

                    # 转换回numpy
                    cell_prob_np = cell_prob.squeeze().cpu().numpy()

                    # 生成二值掩码
                    mask = (cell_prob_np > cellprob_threshold).astype(np.uint8)

                    # 调整回原始尺寸
                    if mask.shape != img.shape[:2]:
                        mask = (
                            torch.nn.functional.interpolate(
                                torch.from_numpy(mask)
                                .unsqueeze(0)
                                .unsqueeze(0)
                                .float(),
                                size=img.shape[:2],
                                mode="nearest",
                            )
                            .squeeze()
                            .numpy()
                            .astype(np.uint8)
                        )

                    # 生成流场（这里简化处理，实际应该基于细胞边界）
                    flow_y = np.zeros_like(mask, dtype=np.float32)
                    flow_x = np.zeros_like(mask, dtype=np.float32)
                    flow = np.stack([flow_y, flow_x], axis=0)

                masks.append(mask)
                flows.append(flow)
                styles.append(features.squeeze().cpu().numpy())

        return masks, flows, styles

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
                self.net.load_model(model_path, multigpu=False, strict=True)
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
