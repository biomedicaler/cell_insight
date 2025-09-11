"""
TransformerMP网络架构
基于SAM的Vision Transformer，用于细胞分割任务
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry
import numpy as np

# 全局设备变量
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TransformerMP(nn.Module):
    """
    基于SAM的Transformer网络，用于细胞分割

    主要修改：
    1. 补丁大小：16×16 → 8×8
    2. 位置编码：64×64 → 32×32
    3. 注意力机制：窗口注意力 → 全局注意力
    4. 输出：3通道（细胞概率 + 流场）
    """

    def __init__(self, backbone="vit_b", ps=8, bsize=256, rdrop=0.4):
        super(TransformerMP, self).__init__()
        checkpoint = "/home/zhoucan/.cellpose/models/sam_vit_b_01ec64.pth"
        # checkpoint = None
        print("checkpoint: ", checkpoint)
        self.encoder = sam_model_registry[backbone](checkpoint).image_encoder
        w = self.encoder.patch_embed.proj.weight.detach()
        nchan = w.shape[0]
        self.ps = ps
        self.encoder.patch_embed.proj = nn.Conv2d(
            3, nchan, stride=ps, kernel_size=ps
        ).to(device)
        self.encoder.patch_embed.proj.weight.data = w[:, :, :: 16 // ps, :: 16 // ps]
        ds = (1024 // 16) // (bsize // ps)
        self.encoder.pos_embed = nn.Parameter(
            self.encoder.pos_embed[:, ::ds, ::ds], requires_grad=True
        )

        self.nout = 3  # 3个通道：细胞概率 + 流场 (x, y)
        self.out = nn.Conv2d(256, self.nout * ps**2, kernel_size=1)
        self.W2 = nn.Parameter(
            torch.eye(self.nout * ps**2).reshape(self.nout * ps**2, self.nout, ps, ps),
            requires_grad=False,
        )

        self.encoder.size_embed = nn.Parameter(
            0 / 32**0.5 * torch.randn(32, 1024), requires_grad=True
        )
        self.diam_labels = nn.Parameter(30.0 * torch.ones(1), requires_grad=False)
        self.diam_mean = nn.Parameter(30.0 * torch.ones(1), requires_grad=False)
        self.mkldnn = False
        self.rdrop = rdrop

        for blk in self.encoder.blocks:
            blk.window_size = 0

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像 [B, 3, 256, 256]

        Returns:
            x: 分割输出 [B, 3, 256, 256]
            features: 特征向量 [B, 256] (占位符)
        """
        x = self.encoder.patch_embed(x)
        if self.encoder.pos_embed is not None:
            x = x + self.encoder.pos_embed

        if self.training and self.rdrop > 0:
            nlay = len(self.encoder.blocks)
            rdrop = (
                torch.rand((len(x), nlay), device=x.device)
                < torch.linspace(0, self.rdrop, nlay, device=x.device)
            ).float()
            for i, blk in enumerate(self.encoder.blocks):
                mask = rdrop[:, i].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                x = x * mask + blk(x) * (1 - mask)
        else:
            for blk in self.encoder.blocks:
                x = blk(x)

        x = self.encoder.neck(x.permute(0, 3, 1, 2))
        x = self.out(x)
        x = F.conv_transpose2d(x, self.W2, stride=self.ps, padding=0)
        return x, torch.randn((x.shape[0], 256), device=x.device)

    def load_model(self, fname, multigpu=True, strict=True):
        """
        加载预训练模型

        Args:
            fname: 模型文件路径
            multigpu: 是否是多GPU模型
            strict: 是否严格加载
        """
        if multigpu:
            state_dict = torch.load(fname, map_location=device)
            from collections import OrderedDict

            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:]  # remove 'module.' of DataParallel/DistributedDataParallel
                new_state_dict[name] = v
            self.load_state_dict(new_state_dict, strict=strict)
        else:
            self.load_state_dict(torch.load(fname), strict=strict)

    def save_model(self, fname):
        """
        保存模型

        Args:
            fname: 保存路径
        """
        torch.save(self.state_dict(), fname)


def create_transformer_mp_model(backbone="vit_l", ps=8, bsize=256, rdrop=0.4):
    """
    创建TransformerMP模型的工厂函数

    Args:
        backbone: 骨干网络类型 ("vit_l", "vit_b", "vit_h")
        ps: 补丁大小
        bsize: 图像大小
        rdrop: 随机dropout率

    Returns:
        TransformerMP: 配置好的模型实例
    """
    model = TransformerMP(backbone=backbone, ps=ps, bsize=bsize, rdrop=rdrop)
    return model


def get_model_info(model):
    """
    获取模型信息

    Args:
        model: TransformerMP模型实例

    Returns:
        dict: 包含模型信息的字典
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "backbone": model.encoder.__class__.__name__,
        "patch_size": model.ps,
        "output_channels": model.nout,
        "dropout_rate": model.rdrop,
        "device": str(model.device),
        "dtype": str(model.dtype),
    }


if __name__ == "__main__":
    # 测试代码
    print("Testing TransformerMP model...")

    # 创建模型
    model = create_transformer_mp_model()
    print(f"Model created successfully on {model.device}")

    # 获取模型信息
    info = get_model_info(model)
    print("Model Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")

    # 测试前向传播
    batch_size = 2
    test_input = torch.randn(batch_size, 3, 256, 256).to(model.device)

    with torch.no_grad():
        output, features = model(test_input)
        print(f"Input shape: {test_input.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Features shape: {features.shape}")

    print("Test completed successfully!")
