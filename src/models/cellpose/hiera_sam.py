import torch
from sam2.build_sam import build_sam2
from torch import nn
import torch.nn.functional as F


class HieraTransformer(nn.Module):
    def __init__(
        self,
        config_file="configs/sam2.1/sam2.1_hiera_b+.yaml",
        checkpoint="/home/wsy_cellspace/data/sam2.1_hiera_base_plus.pt",
        nout=3,
        bsize=256,
        dtype=torch.float32,
        device="cpu",
    ):
        super().__init__()

        device_str = (
            device.type if isinstance(device, torch.device) else str(device)
        )

        custom_overrides = [
            "++model.image_encoder.trunk.window_spec=[8, 4, 16, 8]"
        ]
        sam2_model = build_sam2(
            config_file,
            checkpoint,
            device=device_str,
            hydra_overrides_extra=custom_overrides,
        )
        self.encoder = sam2_model.image_encoder
        del sam2_model

        self.nout = nout
        self.bsize = bsize

        self.smooth1 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
        )
        self.smooth2 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
        )

        self.ps = 4
        self.flow_nout = self.nout - 1
        self.prob_nout = 1

        self.shared_stem = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
        )

        self.flow_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
        )
        self.flow_out = nn.Conv2d(
            256, self.flow_nout * self.ps**2, kernel_size=1
        )
        self.W2_flow = nn.Parameter(
            torch.eye(self.flow_nout * self.ps**2).reshape(
                self.flow_nout * self.ps**2, self.flow_nout, self.ps, self.ps
            ),
            requires_grad=False,
        )

        self.prob_head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.ReLU(inplace=True),
        )
        self.prob_out = nn.Conv2d(
            128, self.prob_nout * self.ps**2, kernel_size=1
        )
        self.W2_prob = nn.Parameter(
            torch.eye(self.prob_nout * self.ps**2).reshape(
                self.prob_nout * self.ps**2, self.prob_nout, self.ps, self.ps
            ),
            requires_grad=False,
        )

        self.dtype = dtype

    def forward(self, x):
        backbone_out = self.encoder(x)
        fpn = backbone_out['backbone_fpn']
        p3, p4, p5 = fpn[0], fpn[1], fpn[2]    # 64、32、16

        #  fusion: 16->32->64
        x = F.interpolate(p5, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.smooth1(x + p4)

        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.smooth2(x + p3)

        x = self.shared_stem(x)

        flow = self.flow_out(self.flow_head(x))
        flow = F.conv_transpose2d(flow, self.W2_flow, stride=self.ps, padding=0)

        prob = self.prob_out(self.prob_head(x))
        prob = F.conv_transpose2d(prob, self.W2_prob, stride=self.ps, padding=0)

        y = torch.cat([flow, prob], dim=1)
        return y, torch.randn((y.shape[0], 256), device=y.device)

    def load_model(self, PATH, device, strict=False):
        state_dict = torch.load(PATH, map_location=device, weights_only=True)
        keys = [k for k in state_dict.keys()]
        if keys[0][:7] == "module.":
            from collections import OrderedDict

            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:]  # remove 'module.' of DataParallel/DistributedDataParallel
                new_state_dict[name] = v
            self.load_state_dict(new_state_dict, strict=strict)
        else:
            self.load_state_dict(state_dict, strict=strict)

        if self.dtype != torch.float32:
            self = self.to(self.dtype)

    @property
    def device(self):
        """
        Get the device of the model.

        Returns:
            torch.device: The device of the model.
        """
        return next(self.parameters()).device

    def save_model(self, filename):
        """
        Save the model to a file.

        Args:
            filename (str): The path to the file where the model will be saved.
        """
        torch.save(self.state_dict(), filename)