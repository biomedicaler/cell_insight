import torch
from sam2.build_sam import build_sam2
from torch import nn
import torch.nn.functional as F


class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, groups=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ProgressiveUpsampleBlock(nn.Module):
    def __init__(self, in_ch, out_ch, groups=16):
        super().__init__()
        self.refine = ConvGNAct(in_ch, out_ch, k=3, groups=groups)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.refine(x)


class DecodeUpBlock(nn.Module):
    def __init__(self, channels=256, groups=32):
        super().__init__()
        self.refine = ConvGNAct(channels, channels, k=3, groups=groups)

    def forward(self, x, size):
        x = F.interpolate(
            x,
            size=size,
            mode="bilinear",
            align_corners=False,
        )
        return self.refine(x)


class GatedSkipAdd(nn.Module):
    def __init__(self, channels=256, groups=32, gate_bias=-2.0):
        super().__init__()
        self.skip_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.gate = nn.Conv2d(channels * 2, channels, 1)
        self.skip_scale = nn.Parameter(torch.tensor(1.0))

        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, gate_bias)

    def forward(self, x, skip):
        skip = self.skip_proj(skip)
        gate = torch.sigmoid(self.gate(torch.cat([x, skip], dim=1)))
        return x + torch.tanh(self.skip_scale) * gate * skip


class FrequencySE(nn.Module):
    """
    Low-capacity frequency-aware channel attention for decoded features.
    """

    def __init__(self, channels=256, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.attn_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        low_freq = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high_freq = (x - low_freq).abs()
        stats = torch.cat(
            [
                F.adaptive_avg_pool2d(x, 1),
                F.adaptive_avg_pool2d(low_freq, 1),
                F.adaptive_avg_pool2d(high_freq, 1),
            ],
            dim=1,
        )
        gate = self.gate(stats)
        return x + torch.tanh(self.attn_scale) * x * gate


class BaseGatedDecodeStage(nn.Module):
    def __init__(self, channels=256, groups=32):
        super().__init__()
        self.up = DecodeUpBlock(channels=channels, groups=groups)
        self.skip_add = GatedSkipAdd(channels=channels, groups=groups)
        self.refine = ConvGNAct(channels, channels, k=3, groups=groups)

    def forward(self, x, skip):
        x = self.up(x, size=skip.shape[-2:])
        x = self.skip_add(x, skip)
        return self.refine(x)


class FreqSEDecodeStage(BaseGatedDecodeStage):
    def __init__(self, channels=256, groups=32, reduction=16):
        super().__init__(channels=channels, groups=groups)
        self.freq_se = FrequencySE(channels=channels, reduction=reduction)

    def forward(self, x, skip):
        x = super().forward(x, skip)
        return self.freq_se(x)


class FreqFusionResampler(nn.Module):
    """
    FreqFusion-style resampling for U-Net decoder stages.

    ALPF is used to upsample the decoded deep feature. AHPF can optionally
    enhance the same-scale skip before the gated residual injection.
    """

    def __init__(
        self,
        channels=256,
        compressed_channels=64,
        lowpass_kernel=5,
        highpass_kernel=3,
        filter_groups=1,
        use_highpass=True,
    ):
        super().__init__()
        self.channels = channels
        self.compressed_channels = compressed_channels
        self.lowpass_kernel = lowpass_kernel
        self.highpass_kernel = highpass_kernel
        self.filter_groups = filter_groups
        self.use_highpass = use_highpass

        self.hr_channel_compressor = nn.Conv2d(
            channels, compressed_channels, 1
        )
        self.lr_channel_compressor = nn.Conv2d(
            channels, compressed_channels, 1
        )
        self.lowpass_encoder = nn.Conv2d(
            compressed_channels,
            filter_groups * lowpass_kernel * lowpass_kernel,
            3,
            padding=1,
        )
        if self.use_highpass:
            self.highpass_encoder = nn.Conv2d(
                compressed_channels,
                filter_groups * highpass_kernel * highpass_kernel,
                3,
                padding=1,
            )
            self.highpass_scale = nn.Parameter(torch.tensor(0.0))

        self.register_buffer(
            "hamming_lowpass",
            self._hamming_filter(lowpass_kernel),
        )
        if self.use_highpass:
            self.register_buffer(
                "hamming_highpass",
                self._hamming_filter(highpass_kernel),
            )

        self._init_filter_generator(self.lowpass_encoder)
        if self.use_highpass:
            self._init_filter_generator(self.highpass_encoder)

    @staticmethod
    def _hamming_filter(kernel_size):
        window_1d = torch.hamming_window(kernel_size, periodic=False)
        window_2d = torch.outer(window_1d, window_1d)
        return window_2d.reshape(1, 1, kernel_size * kernel_size, 1, 1)

    @staticmethod
    def _init_filter_generator(module):
        nn.init.normal_(module.weight, mean=0.0, std=0.001)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

    def _normalize_kernel(self, logits, kernel_size, hamming):
        b, c, h, w = logits.shape
        expected = self.filter_groups * kernel_size * kernel_size
        if c != expected:
            raise ValueError(
                f"Expected {expected} mask channels, got {c}."
            )

        mask = logits.view(
            b,
            self.filter_groups,
            kernel_size * kernel_size,
            h,
            w,
        )
        mask = F.softmax(mask, dim=2, dtype=mask.dtype)
        mask = mask * hamming.to(dtype=mask.dtype)
        eps = torch.finfo(mask.dtype).eps
        return mask / mask.sum(dim=2, keepdim=True).clamp_min(eps)

    @staticmethod
    def _adaptive_filter(x, mask, kernel_size, output_size):
        b, c, h, w = x.shape
        out_h, out_w = output_size
        groups = mask.shape[1]
        if c % groups != 0:
            raise ValueError(
                f"Input channels {c} must be divisible by groups {groups}."
            )

        pad = kernel_size // 2
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        patches = F.unfold(x, kernel_size=kernel_size)
        patches = patches.view(b, c * kernel_size * kernel_size, h, w)
        if (h, w) != (out_h, out_w):
            patches = F.interpolate(
                patches,
                size=(out_h, out_w),
                mode="nearest",
            )
        patches = patches.view(
            b,
            groups,
            c // groups,
            kernel_size * kernel_size,
            out_h,
            out_w,
        )
        return (patches * mask.unsqueeze(2)).sum(dim=3).reshape(
            b, c, out_h, out_w
        )

    def _lowpass_mask(self, compressed_hr, compressed_lr, output_size):
        hr_logits = self.lowpass_encoder(compressed_hr)
        init_mask = self._normalize_kernel(
            hr_logits, self.lowpass_kernel, self.hamming_lowpass
        )
        lr_logits = self.lowpass_encoder(compressed_lr)
        lr_logits = self._adaptive_filter(
            lr_logits,
            init_mask,
            self.lowpass_kernel,
            output_size,
        )
        return self._normalize_kernel(
            hr_logits + lr_logits,
            self.lowpass_kernel,
            self.hamming_lowpass,
        )

    def _highpass_mask(self, compressed_hr, compressed_lr, lowpass_mask):
        output_size = compressed_hr.shape[-2:]
        hr_logits = self.highpass_encoder(compressed_hr)
        lr_logits = self.highpass_encoder(compressed_lr)
        lr_logits = self._adaptive_filter(
            lr_logits,
            lowpass_mask,
            self.lowpass_kernel,
            output_size,
        )
        return self._normalize_kernel(
            hr_logits + lr_logits,
            self.highpass_kernel,
            self.hamming_highpass,
        )

    def forward(self, x, skip):
        output_size = skip.shape[-2:]

        compressed_hr = self.hr_channel_compressor(skip)
        compressed_lr = self.lr_channel_compressor(x)

        if self.use_highpass:
            highpass_scale = torch.tanh(self.highpass_scale)
            init_highpass_logits = self.highpass_encoder(compressed_hr)
            init_highpass_mask = self._normalize_kernel(
                init_highpass_logits,
                self.highpass_kernel,
                self.hamming_highpass,
            )
            compressed_hr_low = self._adaptive_filter(
                compressed_hr,
                init_highpass_mask,
                self.highpass_kernel,
                output_size,
            )
            compressed_hr = (
                compressed_hr
                + highpass_scale * (compressed_hr - compressed_hr_low)
            )

        lowpass_mask = self._lowpass_mask(
            compressed_hr,
            compressed_lr,
            output_size,
        )
        x = self._adaptive_filter(
            x,
            lowpass_mask,
            self.lowpass_kernel,
            output_size,
        )

        if self.use_highpass:
            highpass_mask = self._highpass_mask(
                compressed_hr,
                compressed_lr,
                lowpass_mask,
            )
            skip_smooth = self._adaptive_filter(
                skip,
                highpass_mask,
                self.highpass_kernel,
                output_size,
            )
            skip = skip + highpass_scale * (skip - skip_smooth)

        return x, skip


class FreqFusionDecodeStage(nn.Module):
    def __init__(self, channels=256, groups=32, use_highpass=True):
        super().__init__()
        self.base_up = DecodeUpBlock(channels=channels, groups=groups)
        self.resampler = FreqFusionResampler(
            channels=channels,
            use_highpass=use_highpass,
        )
        self.deep_refine = ConvGNAct(channels, channels, k=3, groups=groups)
        self.freq_resample_scale = nn.Parameter(torch.tensor(0.0))
        self.skip_resample_scale = nn.Parameter(torch.tensor(0.0))
        self.skip_add = GatedSkipAdd(channels=channels, groups=groups)
        self.refine = ConvGNAct(channels, channels, k=3, groups=groups)

    def forward(self, x, skip):
        base_x = self.base_up(x, size=skip.shape[-2:])
        freq_x, freq_skip = self.resampler(x, skip)
        freq_x = self.deep_refine(freq_x)

        x = base_x + torch.tanh(self.freq_resample_scale) * (
            freq_x - base_x
        )
        skip = skip + torch.tanh(self.skip_resample_scale) * (
            freq_skip - skip
        )
        x = self.skip_add(x, skip)
        return self.refine(x)


class HighResolutionRefinementHead(nn.Module):
    def __init__(
        self,
        image_ch=3,
        pred_ch=3,
        hidden_ch=32,
        groups=8,
        scale_init=0.1,
    ):
        super().__init__()
        self.image_stem = ConvGNAct(image_ch, hidden_ch, k=3, groups=groups)
        self.pred_stem = ConvGNAct(pred_ch, hidden_ch, k=3, groups=groups)
        self.fuse = ConvGNAct(hidden_ch * 2, hidden_ch, k=3, groups=groups)
        self.out = nn.Conv2d(hidden_ch, pred_ch, kernel_size=3, padding=1)
        self.refine_scale = nn.Parameter(torch.tensor(scale_init))

        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, image, pred):
        if image.shape[-2:] != pred.shape[-2:]:
            image = F.interpolate(
                image,
                size=pred.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        image = image.to(device=pred.device, dtype=pred.dtype)
        pred = pred.to(dtype=next(self.pred_stem.parameters()).dtype)
        image = image.to(dtype=pred.dtype)

        image_feat = self.image_stem(image)
        pred_feat = self.pred_stem(pred)
        delta = self.out(self.fuse(torch.cat([image_feat, pred_feat], dim=1)))
        return pred + torch.tanh(self.refine_scale) * delta


class ProgressiveFlowDecoder(nn.Module):
    def __init__(self, in_ch=256, flow_ch=2, groups=32):
        super().__init__()
        self.head = ConvGNAct(in_ch, 256, k=3, groups=groups)
        self.up1 = ProgressiveUpsampleBlock(256, 128, groups=16)
        self.up2 = ProgressiveUpsampleBlock(128, 64, groups=16)
        self.out = nn.Conv2d(64, flow_ch, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.head(x)
        x = self.up1(x)
        x = self.up2(x)
        return self.out(x)


class ProgressiveCellProbDecoder(nn.Module):
    def __init__(self, in_ch=256, prob_ch=1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, 128, 3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.ReLU(inplace=True),
        )
        self.up1 = ProgressiveUpsampleBlock(128, 64, groups=16)
        self.up2 = ProgressiveUpsampleBlock(64, 32, groups=8)
        self.out = nn.Conv2d(32, prob_ch, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.head(x)
        x = self.up1(x)
        x = self.up2(x)
        return self.out(x)


class HieraTransformer(nn.Module):
    DECODER_PRESETS = {
        "step0": "base",
        "step00": "base",
        "base": "base",
        "plain": "base",
        "baseline": "base",
        "step1": "freq_se",
        "step01": "freq_se",
        "a2": "freq_se",
        "freq_se": "freq_se",
        "step2": "freqfusion",
        "step02": "freqfusion",
        "freqfusion": "freqfusion",
    }

    def __init__(
        self,
        config_file="configs/sam2.1/sam2.1_hiera_b+.yaml",
        checkpoint="/root/autodl-tmp/cell_insight/checkpoints/sam2.1_hiera_base_plus.pt",
        nout=3,
        bsize=256,
        dtype=torch.float32,
        device="cpu",
        ablation_step="step1",
        high_res_refine=True,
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
        self.dtype = dtype
        self.ablation_step = str(ablation_step).lower()
        self.high_res_refine_enabled = bool(high_res_refine)
        self.flow_nout = self.nout - 1
        self.prob_nout = 1

        decoder_mode = self.DECODER_PRESETS.get(self.ablation_step)
        if decoder_mode is None:
            valid = ", ".join(sorted(self.DECODER_PRESETS))
            raise ValueError(
                f"Unknown hiera ablation_step={ablation_step!r}. Valid: {valid}"
            )
        self.decoder_mode = decoder_mode
        self.fpn_mode = decoder_mode

        if self.decoder_mode == "base":
            self.decode54 = BaseGatedDecodeStage(channels=256)
            self.decode43 = BaseGatedDecodeStage(channels=256)
        elif self.decoder_mode == "freq_se":
            self.decode54 = FreqSEDecodeStage(channels=256)
            self.decode43 = FreqSEDecodeStage(channels=256)
        elif self.decoder_mode == "freqfusion":
            self.decode54 = FreqFusionDecodeStage(
                channels=256,
                use_highpass=True,
            )
            self.decode43 = FreqFusionDecodeStage(
                channels=256,
                use_highpass=False,
            )
        else:
            raise ValueError(
                f"Unsupported decoder_mode={self.decoder_mode!r}"
            )

        self.shared_stem = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
        )
        self.flow_decoder = ProgressiveFlowDecoder(
            in_ch=256,
            flow_ch=self.flow_nout,
        )
        self.prob_decoder = ProgressiveCellProbDecoder(
            in_ch=256,
            prob_ch=self.prob_nout,
        )
        self.high_res_refine = (
            HighResolutionRefinementHead(image_ch=3, pred_ch=self.nout)
            if self.high_res_refine_enabled
            else None
        )

        if self.dtype != torch.float32:
            self.to(self.dtype)

    def forward(self, x):
        image = x
        backbone_out = self.encoder(x)
        fpn = backbone_out["backbone_fpn"]

        p3, p4, p5 = fpn[0], fpn[1], fpn[2]
        decoder_dtype = next(self.decode54.parameters()).dtype
        p3 = p3.to(dtype=decoder_dtype)
        p4 = p4.to(dtype=decoder_dtype)
        p5 = p5.to(dtype=decoder_dtype)

        x = self.decode54(p5, p4)
        x = self.decode43(x, p3)
        x = self.shared_stem(x)

        flow = self.flow_decoder(x)
        prob = self.prob_decoder(x)
        y = torch.cat([flow, prob], dim=1)
        if self.high_res_refine is not None:
            y = self.high_res_refine(image, y)
        feature_vec = x.mean(dim=(2, 3))
        return y, feature_vec

    def load_model(self, PATH, device, strict=False):
        state_dict = torch.load(PATH, map_location=device, weights_only=True)
        keys = [k for k in state_dict.keys()]

        if len(keys) > 0 and keys[0][:7] == "module.":
            from collections import OrderedDict

            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:]
                new_state_dict[name] = v
            self.load_state_dict(new_state_dict, strict=strict)
        else:
            self.load_state_dict(state_dict, strict=strict)

        if self.dtype != torch.float32:
            self.to(self.dtype)

    @property
    def device(self):
        return next(self.parameters()).device

    def save_model(self, filename):
        torch.save(self.state_dict(), filename)
