import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import os
from collections import OrderedDict

from ..base_model import BaseModel
from ..registry import register_model
from .vit_sam import Transformer


class AdapterBlock(nn.Module):
    def __init__(self, channels: int = 256):
        super(AdapterBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = F.gelu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        
        return residual + x


class CellposeSpecialistTransformer(Transformer):
    def __init__(
        self,
        backbone: str = "vit_l",
        ps: int = 8,
        nout: int = 3,
        bsize: int = 256,
        rdrop: float = 0.4,
        checkpoint: Optional[str] = None,
        dtype: torch.dtype = torch.float32,
        use_adapter: bool = True,
        freeze_encoder: bool = True,
        freeze_head: bool = False,
        adapter_channels: int = 256,
    ):
        super(CellposeSpecialistTransformer, self).__init__(
            backbone=backbone,
            ps=ps,
            nout=nout,
            bsize=bsize,
            rdrop=rdrop,
            checkpoint=checkpoint,
            dtype=dtype,
        )
        
        self.use_adapter = use_adapter
        self.adapter = AdapterBlock(channels=adapter_channels)
        
        self.freeze_encoder = freeze_encoder
        self.freeze_head = freeze_head
        self._set_freeze_status()
    
    def _set_freeze_status(self) -> None:
        for param in self.encoder.parameters():
            param.requires_grad = not self.freeze_encoder
        
        for param in self.out.parameters():
            param.requires_grad = not self.freeze_head
        
        for param in self.adapter.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.encoder.patch_embed(x)
        
        if self.encoder.pos_embed is not None:
            x = x + self.encoder.pos_embed
        
        if self.training and self.rdrop > 0:
            nlay = len(self.encoder.blocks)
            rdrop = (
                torch.rand((len(x), nlay), device=x.device)
                < torch.linspace(0, self.rdrop, nlay, device=x.device)
            ).to(x.dtype)
            for i, blk in enumerate(self.encoder.blocks):
                mask = rdrop[:, i].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                x = x * mask + blk(x) * (1 - mask)
        else:
            for blk in self.encoder.blocks:
                x = blk(x)
        
        x = self.encoder.neck(x.permute(0, 3, 1, 2))
        
        if self.use_adapter:
            x = self.adapter(x)
        
        x1 = self.out(x)
        x1 = F.conv_transpose2d(x1, self.W2, stride=self.ps, padding=0)
        
        return x1, torch.randn((x.shape[0], 256), device=x.device)
    
    def load_model(self, PATH: str, device: Optional[torch.device] = None, strict: bool = False) -> None:
        """加载模型权重，处理 DDP 前缀和 strict=False"""
        if device is None:
            device = self.device
        
        state_dict = torch.load(PATH, map_location=device, weights_only=True)
        
        keys = list(state_dict.keys())
        if keys and keys[0][:7] == "module.":
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:]
                new_state_dict[name] = v
            state_dict = new_state_dict
        
        model_keys = set(self.state_dict().keys())
        state_dict_keys = set(state_dict.keys())
        
        matched_keys = model_keys & state_dict_keys
        missing_keys = model_keys - state_dict_keys
        unexpected_keys = state_dict_keys - model_keys
        
        self.load_state_dict(state_dict, strict=strict)
        
        # print(f"✅ 模型权重加载完成: {PATH}")
        # print(f"   - 匹配的键数量: {len(matched_keys)}")
        # if missing_keys:
        #     print(f"   - 缺失的键数量: {len(missing_keys)}")
        #     if len(missing_keys) <= 10:
        #         print(f"   - 缺失的键: {sorted(missing_keys)}")
        #     else:
        #         print(f"   - 缺失的键（前10个）: {sorted(list(missing_keys))[:10]}...")
        # if unexpected_keys:
        #     print(f"   - 意外的键数量: {len(unexpected_keys)}")
        #     if len(unexpected_keys) <= 10:
        #         print(f"   - 意外的键: {sorted(unexpected_keys)}")
        #     else:
        #         print(f"   - 意外的键（前10个）: {sorted(list(unexpected_keys))[:10]}...")
        
        if self.dtype != torch.float32:
            self = self.to(self.dtype)


@register_model("cellpose_specialist", "cellpose/config.yaml")
class CellposeSpecialist(BaseModel):
 
    def __init__(self, config: dict = None):
        if config is None:
            config = self._load_config()

        super().__init__(config)

        self.pretrained_model = config.get("pretrained_model", None)
        self.diam_mean = config.get("diam_mean", 30.0)
        device_str = config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(device_str)
        self.use_bfloat16 = config.get("use_bfloat16", True)

        self.backbone = config.get("backbone", "vit_l")
        self.patch_size = config.get("patch_size", 8)
        self.bsize = config.get("bsize", 256)
        self.rdrop = config.get("rdrop", 0.4)

        self.use_adapter = config.get("use_adapter", True)
        self.freeze_encoder = config.get("freeze_encoder", True)
        self.freeze_head = config.get("freeze_head", False)
        self.adapter_channels = config.get("adapter_channels", 256)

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

    def _build_model(self) -> None:
        self.net = CellposeSpecialistTransformer(
            backbone=self.backbone,
            ps=self.patch_size,
            bsize=self.bsize,
            rdrop=self.rdrop,
            use_adapter=self.use_adapter,
            freeze_encoder=self.freeze_encoder,
            freeze_head=self.freeze_head,
            adapter_channels=self.adapter_channels,
        )

        self.net = self.net.to(self.device)

        # if self.use_bfloat16 and self.device.type == "cuda":
        #     self.net = self.net.to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.net(x)
        return output

    def get_model_info(self) -> dict:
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
                "use_adapter": self.use_adapter,
                "freeze_encoder": self.freeze_encoder,
                "freeze_head": self.freeze_head,
                "adapter_channels": self.adapter_channels,
            }
        )
        return info

    def load_model(self, model_path: str) -> None:
        if os.path.exists(model_path):
            try:
                self.net.load_model(model_path, device=self.device, strict=False)
                print(f"✅ 模型权重加载成功: {model_path}")
            except Exception as e:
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
            # 使用 Transformer 的保存方法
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


def create_cellpose_specialist_model(config: dict = None) -> CellposeSpecialist:
    """创建 Cellpose Specialist 模型

    Args:
        config: 模型配置，如果为None则从配置文件加载

    Returns:
        CellposeSpecialist: 模型实例
    """
    return CellposeSpecialist(config)
