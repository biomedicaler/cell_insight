import torch
import torch.nn as nn
import torch.nn.functional as F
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
    """上采样后用 FiLM(style) 调制，最后残差卷积块（无跳跃连接）。"""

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
            conv_in = in_channels
            self.conv = ResidualDoubleConv(conv_in, out_channels, conv_in // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            conv_in = in_channels // 2
            self.conv = ResidualDoubleConv(conv_in, out_channels)
        self.film = FiLM(style_dim, conv_in)

    def forward(self, x1: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        x = self.film(x1, style)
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

        if img_size <= 0 or patch_size <= 0:
            raise ValueError(f"img_size and patch_size must be positive, got {img_size=}, {patch_size=}")
        if img_size % patch_size != 0:
            raise ValueError(f"img_size must be divisible by patch_size, got {img_size=}, {patch_size=}")
        gh = img_size // patch_size
        gw = img_size // patch_size
        self._grid_h = gh
        self._grid_w = gw
        self.num_patches = gh * gw
        self.num_masked = min(
            self.num_patches, max(0, int(round(self.num_patches * mask_ratio)))
        )

        factor = 2 if bilinear else 1
        bot_ch = 1024 // factor

        self.inc = ResidualDoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, bot_ch)

        self.style_encoder = StyleEncoder(bot_ch, style_dim)

        self.up1 = Up(bot_ch, 256, style_dim, bilinear)
        self.up2 = Up(256, 128, style_dim, bilinear)
        self.up3 = Up(128, 64, style_dim, bilinear)
        self.up4 = Up(64, 64, style_dim, bilinear)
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
        if H != self.img_size or W != self.img_size:
            raise ValueError(
                f"Input spatial size must match model img_size ({self.img_size}x{self.img_size}), "
                f"got {H}x{W}"
            )
        device = x.device
        dtype = x.dtype
        gh, gw = self._grid_h, self._grid_w
        ps = self.patch_size

        flat = torch.zeros(B, self.num_patches, device=device, dtype=dtype)
        if self.num_masked > 0:
            shuffled = torch.argsort(torch.rand(B, self.num_patches, device=device), dim=-1)
            chosen = shuffled[:, : self.num_masked]
            ones = torch.ones(B, self.num_masked, device=device, dtype=dtype)
            flat.scatter_(1, chosen, ones)
        mask_grid = flat.view(B, 1, gh, gw)
        mask = F.interpolate(mask_grid, size=(H, W), mode="nearest")
        return mask

    def apply_patch_mask(self, x: torch.Tensor, pixel_mask: torch.Tensor) -> torch.Tensor:
        """可见区域保留原值，遮挡区域替换为可学习 mask_token。"""
        return x * (1.0 - pixel_mask) + self.mask_token * pixel_mask

    def _forward_network(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.inc(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        x = self.down4(x)
        style = self.encode_style(x)
        x = self.up1(x, style)
        x = self.up2(x, style)
        x = self.up3(x, style)
        x = self.up4(x, style)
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
        return {
            "pred": pred,
            "pixel_mask": pixel_mask,
            "masked_input": x_in,
            "style": style,
        }


if __name__ == "__main__":
    m = MAEUNet(n_channels=3, out_channels=3, bilinear=True)
    x = torch.randn(2, 3, 256, 256)
    d = m.forward_mae(x)
    print("pred", d["pred"].shape, "mask", d["pixel_mask"].shape)
    y = m(x)
    print("forward", y.shape)
