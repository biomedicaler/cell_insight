import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Dict, Optional, Tuple


class ResidualDoubleConv(nn.Module):
    """两级 3×3 卷积 + BN + ReLU，带残差连接（必要时 1×1 对齐通道）。"""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: Optional[int] = None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.act = nn.ReLU(inplace=True)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.conv2(self.conv1(x))
        return self.act(out + identity)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            ResidualDoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class FiLM(nn.Module):
    """由一维 style 向量生成每通道 gamma/beta，对拼接后的特征做仿射调制。"""

    def __init__(self, style_dim: int, num_channels: int):
        super().__init__()
        self.num_channels = num_channels
        self.fc = nn.Linear(style_dim, 2 * num_channels)
        nn.init.zeros_(self.fc.weight)
        with torch.no_grad():
            self.fc.bias[:num_channels].fill_(1.0)
            self.fc.bias[num_channels:].zero_()

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W], style: [B, style_dim]
        gb = self.fc(style).view(style.size(0), 2 * self.num_channels, 1, 1)
        gamma, beta = gb.chunk(2, dim=1)
        return gamma * x + beta


class Up(nn.Module):
    """上采样后与 skip 拼接，再用 FiLM(style) 调制，最后残差卷积块。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        style_dim: int,
        bilinear: bool = True,
    ):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = ResidualDoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = ResidualDoubleConv(in_channels, out_channels)
        concat_ch = in_channels
        self.film = FiLM(style_dim, concat_ch)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        x = self.film(x, style)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class StyleEncoder(nn.Module):
    """encoder 最深层特征全局池化得到一维向量，再 MLP 映射到 style_dim。"""

    def __init__(self, in_channels: int, style_dim: int):
        super().__init__()
        hidden = max(style_dim, in_channels)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, style_dim),
        )

    def forward(self, bottleneck: torch.Tensor) -> torch.Tensor:
        # bottleneck: [B, C, H, W]
        g = F.adaptive_avg_pool2d(bottleneck, 1).flatten(1)
        return self.mlp(g)


class MAEUNet(nn.Module):
    """
    U-Net：残差块 + decoder 拼接阶段 FiLM(style)。
    style 来自 encoder 最后一层（bottleneck）的全局池化后经 MLP。
    """

    def __init__(
        self,
        n_channels: int,
        out_channels: int,
        bilinear: bool = True,
        style_dim: int = 256,
        img_size: int = 256,
        patch_size: int = 16,
        mask_ratio: float = 0.25,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.style_dim = style_dim
        self.img_size = img_size
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio

        gh = img_size // patch_size
        gw = img_size // patch_size
        self._grid_h = gh
        self._grid_w = gw
        self.num_patches = gh * gw
        self.num_masked = int(round(self.num_patches * mask_ratio))

        factor = 2 if bilinear else 1
        bot_ch = 1024 // factor

        self.inc = ResidualDoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, bot_ch)

        self.style_encoder = StyleEncoder(bot_ch, style_dim)

        self.up1 = Up(1024, 512 // factor, style_dim, bilinear)
        self.up2 = Up(512, 256 // factor, style_dim, bilinear)
        self.up3 = Up(256, 128 // factor, style_dim, bilinear)
        self.up4 = Up(128, 64, style_dim, bilinear)
        self.outc = OutConv(64, out_channels)

        self.mask_token = nn.Parameter(torch.zeros(1, n_channels, 1, 1))

    def encode_style(self, bottleneck: torch.Tensor) -> torch.Tensor:
        return self.style_encoder(bottleneck)

    def random_patch_mask(self, x: torch.Tensor) -> torch.Tensor:
        """
        返回 pixel-wise mask：被遮挡区域为 1，可见为 0。形状 [B, 1, H, W]。
        固定 patch 网格与 mask 块数（mask_ratio * num_patches）。
        """
        B, _, H, W = x.shape
        ps = self.patch_size
        device = x.device
        dtype = x.dtype
        mask = torch.zeros(B, 1, H, W, device=device, dtype=dtype)
        nw = self._grid_w
        for b in range(B):
            perm = torch.randperm(self.num_patches, device=device)
            chosen = perm[: self.num_masked]
            for pid in chosen:
                ri = pid // nw
                ci = pid % nw
                mask[b, :, ri * ps : (ri + 1) * ps, ci * ps : (ci + 1) * ps] = 1.0
        return mask

    def apply_patch_mask(self, x: torch.Tensor, pixel_mask: torch.Tensor) -> torch.Tensor:
        """可见区域保留原值，遮挡区域替换为可学习 mask_token。"""
        return x * (1.0 - pixel_mask) + self.mask_token * pixel_mask

    def _forward_network(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        style = self.encode_style(x5)
        x = self.up1(x5, x4, style)
        x = self.up2(x, x3, style)
        x = self.up3(x, x2, style)
        x = self.up4(x, x1, style)
        logits = self.outc(x)
        return logits, style

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """整图前向（无 MAE 遮挡），用于推理或微调。"""
        logits, _ = self._forward_network(x)
        return logits

    def forward_mae(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        MAE 预训练：随机遮挡 patch，重建整幅输入（像素空间）。
        返回 pred、pixel_mask（遮挡区域为 1）、可选 style。
        """
        pixel_mask = self.random_patch_mask(x)
        x_in = self.apply_patch_mask(x, pixel_mask)
        pred, style = self._forward_network(x_in)
        return {"pred": pred, "pixel_mask": pixel_mask, "style": style}

    def use_checkpointing(self):
        self.inc = checkpoint(self.inc)
        self.down1 = checkpoint(self.down1)
        self.down2 = checkpoint(self.down2)
        self.down3 = checkpoint(self.down3)
        self.down4 = checkpoint(self.down4)
        self.up1 = checkpoint(self.up1)
        self.up2 = checkpoint(self.up2)
        self.up3 = checkpoint(self.up3)
        self.up4 = checkpoint(self.up4)
        self.outc = checkpoint(self.outc)


if __name__ == "__main__":
    m = MAEUNet(n_channels=3, out_channels=3, bilinear=True)
    x = torch.randn(2, 3, 256, 256)
    d = m.forward_mae(x)
    print("pred", d["pred"].shape, "mask", d["pixel_mask"].shape)
    y = m(x)
    print("forward", y.shape)
