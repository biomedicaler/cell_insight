"""CNNNet encoder retained for pretrained weight compatibility."""
import torch.nn as nn

class CNN_encoder(nn.Module):
    def __init__(self, in_chans=1, depths=[32, 64, 128, 256], sz=3, residual_on=True):
        super().__init__()
        try:
            from scellseg.net_utils import downsample as CNN_downsample
        except ImportError as exc:
            raise ImportError("UNetCNNNet requires the optional scellseg package; classic UNet does not.") from exc
        nbase = [in_chans] + depths
        self.downsample = CNN_downsample(nbase, sz=sz, residual_on=residual_on)

    def forward(self, x, mask_ratio=None):  # 'mask_ratio': to harmonise with the vit model
        embeddings = self.downsample(x)
        mask = None  # to harmonise with the vit model
        return embeddings, mask
