"""
Hiera MAE (Masked Autoencoder) 架构
基于 Meta 官方实现: https://github.com/facebookresearch/hiera

直接复用 hiera_mae.py 中的 MaskedAutoencoderHiera，
此文件作为项目统一 architecture.py 入口。
"""

from .hiera_mae import MaskedAutoencoderHiera, apply_fusion_head
from .hiera import Hiera, HieraBlock, MaskUnitAttention, PatchEmbed, Head


def build_hiera_mae(
    variant: str = "base",
    in_chans: int = 3,
    input_size=(224, 224),
    decoder_embed_dim: int = 512,
    decoder_depth: int = 8,
    decoder_num_heads: int = 16,
    **kwargs,
) -> MaskedAutoencoderHiera:
    """根据变体名称构建 Hiera MAE 模型

    Args:
        variant: 模型变体 tiny / small / base / base_plus / large / huge
        in_chans: 输入通道数
        input_size: 输入尺寸
        decoder_embed_dim: 解码器嵌入维度
        decoder_depth: 解码器深度
        decoder_num_heads: 解码器注意力头数

    Returns:
        MaskedAutoencoderHiera 实例
    """
    variant_configs = {
        "tiny":      {"embed_dim": 96,  "num_heads": 1, "stages": (1, 2, 7, 2)},
        "small":     {"embed_dim": 96,  "num_heads": 1, "stages": (1, 2, 11, 2)},
        "base":      {"embed_dim": 96,  "num_heads": 1, "stages": (2, 3, 16, 3)},
        "base_plus": {"embed_dim": 112, "num_heads": 2, "stages": (2, 3, 16, 3)},
        "large":     {"embed_dim": 144, "num_heads": 2, "stages": (2, 6, 36, 4)},
        "huge":      {"embed_dim": 256, "num_heads": 4, "stages": (2, 6, 36, 4)},
    }

    if variant not in variant_configs:
        raise ValueError(
            f"未知的模型变体: {variant}，"
            f"可选: {list(variant_configs.keys())}"
        )

    cfg = variant_configs[variant]
    model = MaskedAutoencoderHiera(
        in_chans=in_chans,
        input_size=input_size,
        q_pool=2,
        decoder_embed_dim=decoder_embed_dim,
        decoder_depth=decoder_depth,
        decoder_num_heads=decoder_num_heads,
        **cfg,
        **kwargs,
    )
    return model
