"""
CNNNet encoder (scellseg downsample) + 经典 UNet 式 skip decoder（双线性上采样 + concat）。

用于 phase→荧光等 image-to-image：encoder 可加载 Microsnoop/CNNNet 预训练权重，
decoder 随机初始化后监督微调。

Encoder 与 ``CNNNet.encoder`` 一致，见 ``src.models.unet.cnn_encoder.CNN_encoder``。
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .cnn_encoder import CNN_encoder

from .architecture import OutConv, Up


class UNetCNNNet(nn.Module):
    """
    Args:
        in_chans: 输入通道数（phase 多为 1）。
        n_classes: 输出通道数（如核荧光 1）。
        depths: encoder 每级通道，默认与 CNNNet 一致 ``[32, 64, 128, 256]``。
        bilinear: 上采样方式，与 ``architecture.UNet`` 一致。
        sz / residual_on: 传入 ``CNN_encoder``，须与预训练 CNNNet 一致以便加载权重。
    """

    def __init__(
        self,
        in_chans: int = 1,
        n_classes: int = 1,
        depths: Optional[Sequence[int]] = None,
        *,
        bilinear: bool = True,
        sz: int = 3,
        residual_on: bool = True,
    ) -> None:
        super().__init__()
        if depths is None:
            depths = [32, 64, 128, 256]
        self.depths: Tuple[int, ...] = tuple(int(d) for d in depths)
        if len(self.depths) < 2:
            raise ValueError(f"depths 至少 2 级，当前: {self.depths}")

        self.in_chans = in_chans
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.encoder = CNN_encoder(
            in_chans=in_chans, depths=list(self.depths), sz=sz, residual_on=residual_on
        )

        # bottom: e_{L-1}；依次与 e_{L-2}, ..., e_0 skip
        ups: List[Up] = []
        for i in range(len(self.depths) - 1, 0, -1):
            inc = self.depths[i] + self.depths[i - 1]
            outc = self.depths[i - 1]
            ups.append(Up(inc, outc, bilinear))
        self.ups = nn.ModuleList(ups)

        self.outc = OutConv(self.depths[0], n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ``[B, in_chans, H, W]``，H/W 需能被 ``2**(len(depths)-1)`` 整除（与 CNN encoder 一致）。

        Returns:
            ``[B, n_classes, H, W]``
        """
        emb, _ = self.encoder(x, mask_ratio=None)
        return self.decode_from_encoder_features(emb)

    def decode_from_encoder_features(self, emb: List[torch.Tensor]) -> torch.Tensor:
        """给定 encoder 输出的多级特征列表（与 ``CNN_encoder`` 顺序一致），只做 decoder。"""
        if len(emb) != len(self.depths):
            raise ValueError(
                f"特征级数 {len(emb)} 与 depths {len(self.depths)} 不一致"
            )
        x = emb[-1]
        for idx, up in enumerate(self.ups):
            skip = emb[len(emb) - 2 - idx]
            x = up(x, skip)
        return self.outc(x)

    def load_encoder_state_dict(
        self,
        state_dict: dict,
        *,
        strip_prefixes: Tuple[str, ...] = ("encoder.", "module.encoder."),
        strict: bool = False,
    ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """
        从完整 CNNNet / UNetCNNNet checkpoint 中抽取 encoder 权重。

        Returns:
            ``(missing_keys, unexpected_keys)`` 来自 ``load_state_dict``。
        """
        cleaned = dict(state_dict)
        if any(k.startswith("model.") for k in cleaned):
            cleaned = {
                k[6:] if k.startswith("model.") else k: v for k, v in cleaned.items()
            }
        if any(k.startswith("module.") for k in cleaned):
            cleaned = {k.replace("module.", "", 1): v for k, v in cleaned.items()}

        enc_sd = {}
        for k, v in cleaned.items():
            for pref in strip_prefixes:
                if k.startswith(pref):
                    enc_sd[k[len(pref) :]] = v
                    break

        from ...training.weight_loading import load_model_weights
        result = load_model_weights(self.encoder, enc_sd, strict=strict)
        return tuple(result.missing_keys), tuple(result.unexpected_keys)
