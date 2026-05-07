"""
Hiera MAE 模型实现
基于 Meta Hiera 的 Masked Autoencoder 自监督预训练
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import os

from ..base_model import BaseModel
from ..registry import register_model
from .architecture import MaskedAutoencoderHiera, build_hiera_mae


@register_model("hiera_mae", "hiera/config.yaml")
class HieraMAEModel(BaseModel):
    """
    Hiera MAE 模型包装器
    用于 Masked Autoencoder 自监督预训练
    """

    def __init__(self, config: Dict[str, Any] = None):
        if config is None:
            config = self._load_config()

        super().__init__(config)

        self.variant = self.config.get("variant", "base")
        self.in_chans = self.config.get("in_chans", 3)
        self.input_size = tuple(self.config.get("input_size", [224, 224]))
        self.decoder_embed_dim = self.config.get("decoder_embed_dim", 512)
        self.decoder_depth = self.config.get("decoder_depth", 8)
        self.decoder_num_heads = self.config.get("decoder_num_heads", 16)
        self.mask_ratio = self.config.get("mask_ratio", 0.6)
        self.norm_pix_loss = self.config.get("norm_pix_loss", True)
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
        self.model = build_hiera_mae(
            variant=self.variant,
            in_chans=self.in_chans,
            input_size=self.input_size,
            decoder_embed_dim=self.decoder_embed_dim,
            decoder_depth=self.decoder_depth,
            decoder_num_heads=self.decoder_num_heads,
            norm_pix_loss=self.norm_pix_loss,
        ).to(self.device)

    def forward(
        self,
        x: torch.Tensor,
        mask_ratio: Optional[float] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播 (MAE 训练模式)

        Args:
            x: 输入图像 [B, C, H, W]
            mask_ratio: 掩码比例，None 则使用默认值
            mask: 可选的预定义掩码

        Returns:
            (loss, pred, label, mask)
        """
        if mask_ratio is None:
            mask_ratio = self.mask_ratio
        return self.model(x, mask_ratio=mask_ratio, mask=mask)

    def forward_encoder(
        self,
        x: torch.Tensor,
        mask_ratio: Optional[float] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """仅编码器前向（用于特征提取或下游任务微调）"""
        if mask_ratio is None:
            mask_ratio = self.mask_ratio
        return self.model.forward_encoder(x, mask_ratio, mask=mask)

    def get_model_info(self) -> dict:
        info = super().get_model_info()
        info.update({
            "variant": self.variant,
            "in_chans": self.in_chans,
            "input_size": self.input_size,
            "decoder_embed_dim": self.decoder_embed_dim,
            "decoder_depth": self.decoder_depth,
            "decoder_num_heads": self.decoder_num_heads,
            "mask_ratio": self.mask_ratio,
            "norm_pix_loss": self.norm_pix_loss,
            "device": str(self.device),
        })
        return info

    @staticmethod
    def _interpolate_pos_embed(
        old_embed: torch.Tensor,
        old_grid: Tuple[int, int],
        new_grid: Tuple[int, int],
    ) -> torch.Tensor:
        """对位置编码做 2D 双三次插值

        Args:
            old_embed: [1, N_old, C]
            old_grid: (H_old, W_old)  — N_old = H_old * W_old
            new_grid: (H_new, W_new)  — N_new = H_new * W_new

        Returns:
            [1, N_new, C]
        """
        C = old_embed.shape[-1]
        embed_2d = old_embed.reshape(1, old_grid[0], old_grid[1], C)
        embed_2d = embed_2d.permute(0, 3, 1, 2)  # [1, C, H, W]
        embed_2d = F.interpolate(
            embed_2d.float(), size=new_grid, mode="bicubic", align_corners=False
        )
        embed_2d = embed_2d.permute(0, 2, 3, 1)  # [1, H_new, W_new, C]
        return embed_2d.reshape(1, new_grid[0] * new_grid[1], C)

    def _adapt_state_dict(self, state_dict: dict) -> dict:
        """检查并适配位置编码 shape，不匹配时做 2D 插值"""
        model_state = self.model.state_dict()

        patch_stride = self.model.patch_stride  # (4, 4)
        q_stride = self.model.q_stride          # (2, 2)
        q_pool = self.model.q_pool              # 2

        # --- encoder pos_embed ---
        key = "pos_embed"
        if key in state_dict and key in model_state:
            old_pe = state_dict[key]
            new_pe = model_state[key]
            if old_pe.shape != new_pe.shape:
                old_n = old_pe.shape[1]
                new_n = new_pe.shape[1]
                old_h = old_w = int(math.sqrt(old_n))
                new_h = new_w = int(math.sqrt(new_n))
                assert old_h * old_w == old_n, f"pos_embed 无法推断 grid: N={old_n}"
                assert new_h * new_w == new_n, f"pos_embed 无法推断 grid: N={new_n}"
                print(
                    f"🔄 pos_embed 插值: [{old_h}x{old_w}] -> [{new_h}x{new_w}]"
                )
                state_dict[key] = self._interpolate_pos_embed(
                    old_pe, (old_h, old_w), (new_h, new_w)
                )

        # --- decoder pos_embed ---
        key = "decoder_pos_embed"
        if key in state_dict and key in model_state:
            old_pe = state_dict[key]
            new_pe = model_state[key]
            if old_pe.shape != new_pe.shape:
                old_n = old_pe.shape[1]
                new_n = new_pe.shape[1]
                old_h = old_w = int(math.sqrt(old_n))
                new_h = new_w = int(math.sqrt(new_n))
                assert old_h * old_w == old_n, f"decoder_pos_embed 无法推断 grid: N={old_n}"
                assert new_h * new_w == new_n, f"decoder_pos_embed 无法推断 grid: N={new_n}"
                print(
                    f"🔄 decoder_pos_embed 插值: [{old_h}x{old_w}] -> [{new_h}x{new_w}]"
                )
                state_dict[key] = self._interpolate_pos_embed(
                    old_pe, (old_h, old_w), (new_h, new_w)
                )

        return state_dict

    def load_model(self, model_path: str):
        if not os.path.exists(model_path):
            print(f"⚠️ 模型文件不存在: {model_path}")
            return

        try:
            checkpoint = torch.load(
                model_path, map_location=self.device, weights_only=False
            )

            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "model_state" in checkpoint:
                state_dict = checkpoint["model_state"]
            else:
                state_dict = checkpoint

            if state_dict and any(k.startswith("model.") for k in state_dict):
                state_dict = {
                    k[6:]: v for k, v in state_dict.items()
                    if k.startswith("model.")
                }

            state_dict = self._adapt_state_dict(state_dict)

            self.model.load_state_dict(state_dict, strict=False)
            print(f"✅ 模型权重加载成功: {model_path}")
        except Exception as e:
            print(f"❌ 模型权重加载失败: {e}")

    def save_model(self, model_path: str) -> None:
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
        except Exception as e:
            print(f"❌ 模型权重保存失败: {e}")

    def extract_encoder(self) -> nn.Module:
        """提取编码器部分，用于下游任务微调

        返回的编码器包含 patch_embed、pos_embed、blocks、encoder_norm
        """
        return self.model


def create_hiera_mae_model(config: dict = None) -> HieraMAEModel:
    """创建 Hiera MAE 模型

    Args:
        config: 模型配置，如果为 None 则从配置文件加载

    Returns:
        HieraMAEModel 实例
    """
    return HieraMAEModel(config)
