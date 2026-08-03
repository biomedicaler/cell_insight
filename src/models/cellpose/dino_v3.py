from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True

_DINO_INSTALL_HINT = (
    "DINOv3 is required when model.net_type='dino'. Install it in the same "
    "Python environment used to run training, for example:\n"
    "  python -m pip install --no-deps "
    "https://github.com/facebookresearch/dinov3/archive/refs/heads/main.zip\n"
    "  python -m pip install ftfy omegaconf regex submitit termcolor"
)


def normalize_dino_model_name(model_name="vitl"):
    """Normalize DINO backbone aliases to Cellpose's vitl/vitb names."""
    name = str(model_name or "vitl").lower().replace("_", "-")
    if name in {"cpdino", "vitl", "vit-l", "large", "l"}:
        return "vitl"
    if name in {"cpdino-vitb", "vitb", "vit-b", "base", "b"}:
        return "vitb"
    raise ValueError("Unknown DINO backbone {!r}; use 'vitl' or 'vitb'.".format(model_name))


def _dinov3_factory(model_name):
    try:
        from dinov3.hub.backbones import dinov3_vitb16, dinov3_vitl16
    except ImportError as exc:
        raise ImportError(_DINO_INSTALL_HINT) from exc

    return dinov3_vitl16 if model_name == "vitl" else dinov3_vitb16


class DINOTransformer(nn.Module):
    def __init__(
        self,
        model_name="vitl",
        ps=8,
        nout=3,
        bsize=384,
        rdrop=0.4,
        dtype=torch.float32,
    ):
        super().__init__()

        self.model_name = normalize_dino_model_name(model_name)
        self.backbone = "dino_" + self.model_name
        self.ps = ps
        self.nout = nout
        self.bsize = bsize
        self.rdrop = rdrop
        self.dtype = dtype

        vit_model = _dinov3_factory(self.model_name)
        self.encoder = vit_model(pretrained=False)

        patch_proj = self.encoder.patch_embed.proj
        patch_proj.stride = (ps, ps)
        patch_proj.padding = (ps // 2, ps // 2) if ps < 16 else (0, 0)
        feat_dim = patch_proj.weight.shape[0]

        self.out = nn.Linear(feat_dim, nout * ps**2, dtype=dtype)
        self.W2 = nn.Parameter(
            torch.eye(nout * ps**2, dtype=dtype).reshape(nout * ps**2, nout, ps, ps),
            requires_grad=False,
        )

        self.diam_labels = nn.Parameter(torch.tensor([30.0]), requires_grad=False)
        self.diam_mean = nn.Parameter(torch.tensor([30.0]), requires_grad=False)

        if dtype != torch.float32:
            self.to(dtype)

    def forward(self, x):
        patch_proj = self.encoder.patch_embed.proj
        if x.shape[1] > patch_proj.weight.shape[1]:
            raise ValueError(
                "DINOTransformer expects at most {} input channels, got {}.".format(
                    patch_proj.weight.shape[1], x.shape[1]
                )
            )

        x = F.conv2d(
            x,
            patch_proj.weight[:, : x.shape[1]],
            bias=patch_proj.bias,
            stride=patch_proj.stride,
            padding=patch_proj.padding,
        )
        hw_tuple = (x.shape[-2], x.shape[-1])
        x = x.flatten(2).transpose(1, 2)
        x = self.encoder.patch_embed.norm(x)

        batch_size = x.shape[0]
        x = torch.cat(
            [
                self.encoder.cls_token.expand(batch_size, -1, -1),
                self.encoder.storage_tokens.expand(batch_size, -1, -1),
                x,
            ],
            dim=1,
        )

        rope_sincos = self.encoder.rope_embed(H=hw_tuple[0], W=hw_tuple[1])
        if self.training and self.rdrop > 0:
            nlay = len(self.encoder.blocks)
            rdrop = (
                torch.rand((batch_size, nlay), device=x.device)
                < torch.linspace(0, self.rdrop, nlay, device=x.device)
            ).to(x.dtype)
            for i, blk in enumerate(self.encoder.blocks):
                mask = rdrop[:, i].unsqueeze(-1).unsqueeze(-1)
                x = x * mask + blk(x, rope_sincos) * (1 - mask)
        else:
            for blk in self.encoder.blocks:
                x = blk(x, rope_sincos)

        x = self.encoder.norm(x)
        num_prefix_tokens = 1 + self.encoder.storage_tokens.shape[1]
        x = x[:, num_prefix_tokens:]

        x1 = self.out(x)
        x1 = x1.reshape(
            (x.shape[0], hw_tuple[0], hw_tuple[1], self.nout * self.ps**2)
        )
        x1 = x1.permute(0, 3, 1, 2)
        x1 = F.conv_transpose2d(x1, self.W2, stride=self.ps, padding=0)

        features = torch.zeros((x.shape[0], 256), device=x.device, dtype=x1.dtype)
        return x1, features

    def load_pretrained(self, root=None):
        root = Path(__file__).parent / "models" if root is None else Path(root)
        filename = (
            "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
            if self.model_name == "vitl"
            else "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
        )
        self.encoder.load_state_dict(
            torch.load(root / filename, map_location=self.device),
            strict=True,
        )

    def load_model(self, path, device, strict=False):
        try:
            state_dict = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(path, map_location=device)

        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

        keys = list(state_dict.keys())
        if keys and keys[0].startswith("module."):
            state_dict = OrderedDict((k[7:], v) for k, v in state_dict.items())

        self.load_state_dict(state_dict, strict=strict)

        if self.dtype != torch.float32:
            self.to(self.dtype)

    @property
    def device(self):
        return next(self.parameters()).device

    def save_model(self, filename):
        torch.save(self.state_dict(), filename)
