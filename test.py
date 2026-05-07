"""
unet Pipeline (3-head: foreground / center / intensity)
输出 3 通道，训练时分头监督，推理时融合成 1 张 nuclei prior 给 cellpose
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
from src.utils import net_utils
import logging
import wandb
import time
import numpy as np
from scipy.special import expit

logger = logging.getLogger(__name__)


@register_pipeline("w_unet")
class UnetPipeline(BasePipeline):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        pipeline_config = config.get("pipeline", {}).get("config", {})

        self.normalize = pipeline_config.get("normalize", True)
        self.l2_loss_fn = nn.MSELoss().to(self.device)

        self.flows_loss_weight = pipeline_config.get("flows_loss_weight", 1.0)
        init_alpha = float(pipeline_config.get("flows_blend_alpha_init", 0.5))
        init_alpha = min(max(init_alpha, 1e-4), 1.0 - 1e-4)
        self.alpha_logit = nn.Parameter(
            torch.log(torch.tensor(init_alpha / (1.0 - init_alpha),
                                   device=self.device, dtype=torch.float32))
        )

        # --- 3-head loss weights ---
        self.w_fg = pipeline_config.get("loss_weight_fg", 0.45)
        self.w_center = pipeline_config.get("loss_weight_center", 0.20)
        self.w_intensity = pipeline_config.get("loss_weight_intensity", 0.25)
        self.w_corr = pipeline_config.get("loss_weight_corr", 0.10)

        # --- target generation ---
        self.fg_thresh_low = pipeline_config.get("fg_thresh_low", 0.08)
        self.fg_thresh_high = pipeline_config.get("fg_thresh_high", 0.35)
        self.center_peak_thresh = pipeline_config.get("center_peak_thresh", 0.3)
        self.center_pool_size = pipeline_config.get("center_pool_size", 11)
        self.center_sigma = float(pipeline_config.get("center_sigma", 3.0))

        # --- asymmetric regression ---
        self.fp_penalty = pipeline_config.get("fp_penalty", 2.5)

        # --- fusion (3ch → 1ch) ---
        self.fusion_fg_power = pipeline_config.get("fusion_fg_power", 1.5)
        self.fusion_intensity_w = pipeline_config.get("fusion_intensity_weight", 0.8)
        self.fusion_center_w = pipeline_config.get("fusion_center_weight", 0.2)

        self._gauss_kernel = self._make_gaussian_kernel(self.center_sigma)

        self.wandb_config = config.get("wandb", {})
        self.enable_wandb_logging = self.wandb_config.get("enabled", True)
        self.wandb_run = None
        self.epoch_start_time = None
        self._last_loss_dict = None

    # ------------------------------------------------------------------ #
    #  Gaussian helpers for center heatmap generation
    # ------------------------------------------------------------------ #
    def _make_gaussian_kernel(self, sigma: float) -> torch.Tensor:
        ks = int(6 * sigma + 1)
        if ks % 2 == 0:
            ks += 1
        ax = torch.arange(ks, dtype=torch.float32, device=self.device) - ks // 2
        g1d = torch.exp(-0.5 * (ax / sigma) ** 2)
        kernel = g1d[:, None] * g1d[None, :]
        return (kernel / kernel.sum()).view(1, 1, ks, ks)

    def _gaussian_blur_2d(self, x: torch.Tensor) -> torch.Tensor:
        pad = self._gauss_kernel.shape[-1] // 2
        return F.conv2d(F.pad(x, [pad] * 4, mode="reflect"), self._gauss_kernel)

    # ------------------------------------------------------------------ #
    #  Target generation: normalized nuc → (fg, center, intensity)
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _generate_multihead_targets(self, nuc_norm: torch.Tensor) -> torch.Tensor:
        """
        Args:
            nuc_norm: [B, 1, H, W] already in [0, 1]
        Returns:
            [B, 3, H, W]  ch0=soft_fg  ch1=center_heatmap  ch2=intensity
        """
        B = nuc_norm.shape[0]

        y_intensity = nuc_norm

        y_fg = torch.clamp(
            (nuc_norm - self.fg_thresh_low) / (self.fg_thresh_high - self.fg_thresh_low + 1e-8),
            0.0, 1.0,
        )

        ps = self.center_pool_size // 2
        local_max = F.max_pool2d(
            F.pad(nuc_norm, [ps] * 4, mode="reflect"),
            self.center_pool_size, stride=1,
        )
        peaks = ((nuc_norm >= local_max - 1e-5) & (nuc_norm > self.center_peak_thresh)).float()
        y_center = self._gaussian_blur_2d(peaks)
        cmax = y_center.view(B, -1).max(dim=1)[0].view(B, 1, 1, 1)
        cmax = torch.where(cmax < 1e-8, torch.ones_like(cmax), cmax)
        y_center = y_center / cmax

        return torch.cat([y_fg, y_center, y_intensity], dim=1)

    # ------------------------------------------------------------------ #
    #  Normalization utilities
    # ------------------------------------------------------------------ #
    def _normalize99_torch(self, tensor: torch.Tensor,
                           lower: float = 0.6, upper: float = 0.99) -> torch.Tensor:
        tensor = tensor.float()
        B = tensor.shape[0]
        flat = tensor.view(B, -1)
        q = torch.tensor([lower, upper], device=tensor.device, dtype=torch.float32)
        quantiles = torch.quantile(flat, q, dim=1)
        p_lo = quantiles[0].view(B, 1, 1, 1)
        p_hi = quantiles[1].view(B, 1, 1, 1)
        diff = p_hi - p_lo
        diff = torch.where(diff < 1e-6, torch.ones_like(diff), diff)
        return torch.clamp((tensor - p_lo) / diff, 0.0, 1.0)

    def _normalize99(self, array: np.ndarray,
                     lower: float = 0.1, upper: float = 0.99) -> np.ndarray:
        array = array.astype(np.float32)
        if array.ndim == 3:
            array = array[..., np.newaxis]
        B = array.shape[0]
        flat = array.reshape(B, -1)
        qs = np.quantile(flat, [lower, upper], axis=1)
        p_lo = qs[0].reshape(B, 1, 1, 1)
        diff = (qs[1] - qs[0]).reshape(B, 1, 1, 1)
        diff = np.where(diff < 1e-6, np.ones_like(diff), diff)
        return np.clip((array - p_lo) / diff, 0.0, 1.0)

    # ------------------------------------------------------------------ #
    #  Loss functions
    # ------------------------------------------------------------------ #
    def _focal_tversky_loss(self, pred: torch.Tensor, target: torch.Tensor,
                            alpha: float = 0.8, beta: float = 0.2,
                            gamma: float = 1.33) -> torch.Tensor:
        """alpha > beta  ⇒  FP penalized more than FN."""
        p = pred.reshape(-1)
        t = target.reshape(-1)
        TP = (p * t).sum()
        FP = (p * (1.0 - t)).sum()
        FN = ((1.0 - p) * t).sum()
        tversky = (TP + 1e-8) / (TP + alpha * FP + beta * FN + 1e-8)
        return (1.0 - tversky) ** gamma

    def _weighted_center_mse(self, pred: torch.Tensor,
                             target: torch.Tensor) -> torch.Tensor:
        weight = 1.0 + 9.0 * target
        return (weight * (pred - target) ** 2).mean()

    def _asymmetric_huber(self, pred: torch.Tensor,
                          target: torch.Tensor) -> torch.Tensor:
        """over-prediction (FP) gets fp_penalty× heavier penalty."""
        diff = pred - target
        abs_diff = diff.abs()
        huber = torch.where(abs_diff < 1.0, 0.5 * diff ** 2, abs_diff - 0.5)
        w = torch.where(diff > 0, self.fp_penalty, 1.0)
        return (w * huber).mean()

    def _pcc_loss_robust(self, pred: torch.Tensor,
                         target: torch.Tensor) -> torch.Tensor:
        B, C, H, W = pred.shape
        pf = pred.view(B * C, -1)
        tf = target.view(B * C, -1)
        pc = pf - pf.mean(dim=1, keepdim=True)
        tc = tf - tf.mean(dim=1, keepdim=True)
        num = (pc * tc).sum(dim=1)
        den = torch.sqrt((pc ** 2).sum(dim=1)) * torch.sqrt((tc ** 2).sum(dim=1))
        valid = den > 1e-8
        pcc = num[valid] / (den[valid] + 1e-8)
        if pcc.numel() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        return (1.0 - pcc).mean()

    # ------------------------------------------------------------------ #
    #  3-head loss entry
    # ------------------------------------------------------------------ #
    def _loss_fn_3head(self, outputs: torch.Tensor,
                       targets_3ch: torch.Tensor) -> Dict[str, torch.Tensor]:
        pred_fg = torch.sigmoid(outputs[:, 0:1])
        pred_center = torch.sigmoid(outputs[:, 1:2])
        pred_intensity = torch.sigmoid(outputs[:, 2:3])

        y_fg = targets_3ch[:, 0:1]
        y_center = targets_3ch[:, 1:2]
        y_intensity = targets_3ch[:, 2:3]

        loss_fg = self._focal_tversky_loss(pred_fg, y_fg)
        loss_center = self._weighted_center_mse(pred_center, y_center)
        loss_intensity = self._asymmetric_huber(pred_intensity, y_intensity)
        loss_corr = self._pcc_loss_robust(pred_intensity, y_intensity)

        total = (self.w_fg * loss_fg
                 + self.w_center * loss_center
                 + self.w_intensity * loss_intensity
                 + self.w_corr * loss_corr)

        return {
            "total_loss": total,
            "loss_fg": loss_fg,
            "loss_center": loss_center,
            "loss_intensity": loss_intensity,
            "loss_corr": loss_corr,
        }

    # ------------------------------------------------------------------ #
    #  Fusion: 3-head → 1-channel nuclei prior
    # ------------------------------------------------------------------ #
    def _fuse_predictions(self, p_fg: torch.Tensor, p_center: torch.Tensor,
                          p_intensity: torch.Tensor) -> torch.Tensor:
        return (p_fg ** self.fusion_fg_power) * (
            self.fusion_intensity_w * p_intensity + self.fusion_center_w * p_center
        )

    def _fuse_predictions_np(self, pred_sigmoid: np.ndarray) -> np.ndarray:
        """pred_sigmoid: [..., 3]  last dim = (fg, center, intensity)"""
        fg = pred_sigmoid[..., 0:1]
        ct = pred_sigmoid[..., 1:2]
        it = pred_sigmoid[..., 2:3]
        return (fg ** self.fusion_fg_power) * (
            self.fusion_intensity_w * it + self.fusion_center_w * ct
        )

    # ------------------------------------------------------------------ #
    #  Data preparation
    # ------------------------------------------------------------------ #
    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        image = data["image"]
        label = data["label"]
        label_type = data.get("label_type", "mask")
        label_type_str = (
            label_type[0] if isinstance(label_type, (list, tuple)) else label_type
        )

        if label.dtype != torch.float32:
            label = label.float()
        image = image.to(self.device, non_blocking=True)
        label = label.to(self.device, non_blocking=True)

        if self.ensemble_enabled and label_type_str in ["flow_labels", "flows"]:
            nuc_norm = self._normalize99_torch(label[:, 0:1])
            flows = label[:, 1:3]
            targets_3ch = self._generate_multihead_targets(nuc_norm)
            targets = {"mask_3ch": targets_3ch, "flows": flows, "input": image}
        else:
            nuc_norm = self._normalize99_torch(label)
            targets_3ch = self._generate_multihead_targets(nuc_norm)
            targets = {"mask_3ch": targets_3ch}

        return {"input": image, "targets": targets}

    # ------------------------------------------------------------------ #
    #  Loss
    # ------------------------------------------------------------------ #
    def compute_loss(self, outputs: torch.Tensor, targets: Dict) -> torch.Tensor:
        targets_3ch = targets["mask_3ch"]
        is_ensemble = self.ensemble_enabled and "flows" in targets
        loss_dict = self._loss_fn_3head(outputs, targets_3ch)

        if is_ensemble and self.model1 is not None:
            flows_target = targets["flows"]
            inputs = targets.get("input")
            if inputs is None:
                logger.warning("无法获取 inputs，跳过 flows loss 计算")
                self._last_loss_dict = loss_dict
                return loss_dict["total_loss"]

            p_fg = torch.sigmoid(outputs[:, 0:1])
            p_ct = torch.sigmoid(outputs[:, 1:2])
            p_it = torch.sigmoid(outputs[:, 2:3])
            fused = self._fuse_predictions(p_fg, p_ct, p_it)

            alpha = torch.sigmoid(self.alpha_logit)
            model1_in = torch.cat([
                inputs[:, 0:1], alpha * fused, inputs[:, 2:3],
            ], dim=1)

            self.model1.eval()
            pred_flows = self.model1(model1_in)[:, 0:2]
            loss_flows = self.l2_loss_fn(pred_flows, 5 * flows_target)
            loss_dict["loss_flows"] = loss_flows
            loss_dict["total_loss"] = loss_dict["total_loss"] + 0.1 * loss_flows

        self._last_loss_dict = loss_dict
        return loss_dict["total_loss"]

    # ------------------------------------------------------------------ #
    #  Post-processing
    # ------------------------------------------------------------------ #
    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        return {"predictions": predictions.detach()}

    # ------------------------------------------------------------------ #
    #  WandB
    # ------------------------------------------------------------------ #
    def _init_wandb(self):
        if not self.enable_wandb_logging:
            return
        if self.wandb_run is not None:
            return
        try:
            self.wandb_run = wandb.init(
                project=self.wandb_config.get("project", "cellinsight"),
                name=self.wandb_config.get("name", None),
                tags=self.wandb_config.get("tags", []),
                config=self.config,
                entity=self.wandb_config.get("entity", None),
                reinit=True,
            )
            logger.info("✅ wandb初始化成功")
        except Exception as e:
            logger.warning(f"❌ wandb初始化失败: {e}")
            self.enable_wandb_logging = False

    def setup_model(self, model):
        super().setup_model(model)
        if (
            self.ensemble_enabled
            and self.optimizer is not None
            and hasattr(self, "alpha_logit")
        ):
            already_in = any(
                any(p is self.alpha_logit for p in pg.get("params", []))
                for pg in self.optimizer.param_groups
            )
            if not already_in:
                opt_cfg = self.training_config.get("optimizer", {})
                self.optimizer.add_param_group({
                    "params": [self.alpha_logit],
                    "lr": opt_cfg.get("lr", 0.001),
                    "weight_decay": opt_cfg.get("weight_decay", 0.0001),
                })
                logger.info("已将 alpha_logit 加入优化器")

    def on_training_start(self, config: Dict[str, Any]):
        super().on_training_start(config)
        if self.enable_wandb_logging:
            self._init_wandb()

    def _freeze_encoder(self):
        encoder_patterns = ["inc", "down1", "down2", "down3", "down4"]
        frozen = 0
        for name, param in self.model.named_parameters():
            if any(p in name for p in encoder_patterns):
                param.requires_grad = False
                frozen += param.numel()
        logger.info(f"✅ 已冻结 encoder ({frozen:,} 参数)")

    def on_epoch_start(self, epoch: int):
        super().on_epoch_start(epoch)
        if self.enable_wandb_logging:
            self.epoch_start_time = time.time()

    def on_epoch_callback(self, epoch: int,
                          train_metrics: Dict[str, float],
                          val_metrics: Dict[str, float]):
        if not self.enable_wandb_logging or self.wandb_run is None:
            return

        epoch_time = (time.time() - self.epoch_start_time
                      if self.epoch_start_time else None)
        current_lr = self.get_current_lr() if hasattr(self, "get_current_lr") else 0.0
        global_step = self.get_global_step() if hasattr(self, "get_global_step") else epoch

        log_data: Dict[str, Any] = {
            "epoch": epoch,
            "learning_rate": current_lr,
        }

        if "loss" in train_metrics:
            log_data["train_loss"] = train_metrics["loss"]
            log_data["train_metrics/loss"] = train_metrics["loss"]

        if "loss" in val_metrics:
            log_data["val_loss"] = val_metrics["loss"]
            log_data["val_metrics/loss"] = val_metrics["loss"]
            for k in ("loss_fg", "loss_center", "loss_intensity",
                      "loss_corr", "loss_flows"):
                if k in val_metrics:
                    log_data[f"val_metrics/{k}"] = val_metrics[k]

        if epoch_time is not None:
            log_data["timing/epoch_time"] = epoch_time

        if self.ensemble_enabled and hasattr(self, "alpha_logit"):
            with torch.no_grad():
                log_data["ensemble/flow_blend_alpha"] = torch.sigmoid(self.alpha_logit).item()
                log_data["ensemble/flow_blend_alpha_logit"] = self.alpha_logit.item()

        wandb.log(log_data, step=global_step)

    def on_training_completion(self, final_results: Dict[str, Any]):
        super().on_training_completion(final_results)
        if self.enable_wandb_logging and self.wandb_run is not None:
            try:
                wandb.finish()
                logger.info("✅ wandb会话已关闭")
            except Exception as e:
                logger.warning(f"关闭wandb会话失败: {e}")
            finally:
                self.wandb_run = None

    # ------------------------------------------------------------------ #
    #  Validation
    # ------------------------------------------------------------------ #
    def validate_epoch(self, val_loader, use_ema: bool = True) -> Dict[str, float]:
        ema_applied = False
        if use_ema and self.ema is not None:
            self.ema.apply_shadow()
            ema_applied = True

        self.model.eval()

        sums = {k: 0.0 for k in
                ("loss", "loss_fg", "loss_center", "loss_intensity",
                 "loss_corr", "loss_flows")}
        n_batches = 0
        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                processed = self.prepare_data(batch)
                inputs = processed["input"]
                targets = processed["targets"]

                with torch.amp.autocast(device_type=self.device.type,
                                        enabled=amp_enabled, dtype=amp_dtype):
                    outputs = self.model(inputs)
                    loss = self.compute_loss(outputs, targets)

                sums["loss"] += loss.item()
                if self._last_loss_dict is not None:
                    for k in ("loss_fg", "loss_center", "loss_intensity", "loss_corr"):
                        sums[k] += self._last_loss_dict[k].item()
                    if "loss_flows" in self._last_loss_dict:
                        sums["loss_flows"] += self._last_loss_dict["loss_flows"].item()
                n_batches += 1

                if (batch_idx == 0 and self.enable_wandb_logging
                        and wandb.run is not None):
                    self._log_validation_images(inputs, targets, outputs)

        if ema_applied:
            self.ema.restore()

        n = max(n_batches, 1)
        metrics = {k: v / n for k, v in sums.items()}
        if metrics["loss_flows"] == 0.0:
            metrics.pop("loss_flows")
        return metrics

    # ------------------------------------------------------------------ #
    #  Visualization
    # ------------------------------------------------------------------ #
    def _log_validation_images(self, inputs: torch.Tensor,
                               targets: Dict, outputs: torch.Tensor):
        targets_3ch = targets["mask_3ch"]
        n_vis = min(4, inputs.shape[0])

        with torch.no_grad():
            p_fg = torch.sigmoid(outputs[:, 0:1]).cpu().float()
            p_ct = torch.sigmoid(outputs[:, 1:2]).cpu().float()
            p_it = torch.sigmoid(outputs[:, 2:3]).cpu().float()
            fused = self._fuse_predictions(p_fg, p_ct, p_it)

        gt_fg = targets_3ch[:, 0:1].detach().cpu().float()
        gt_ct = targets_3ch[:, 1:2].detach().cpu().float()
        gt_it = targets_3ch[:, 2:3].detach().cpu().float()

        log_images = []
        for i in range(n_vis):
            phase = inputs[i, 0].detach().cpu().float().numpy()
            phase = (phase - phase.min()) / (phase.max() - phase.min() + 1e-6)

            panels = [
                phase,
                gt_it[i, 0].numpy(),
                gt_fg[i, 0].numpy(),
                gt_ct[i, 0].numpy(),
                p_fg[i, 0].numpy(),
                p_ct[i, 0].numpy(),
                p_it[i, 0].numpy(),
                fused[i, 0].numpy(),
            ]
            panels = [np.clip(p, 0.0, 1.0) for p in panels]
            combined = np.concatenate(panels, axis=1)
            caption = (f"S{i}: Phase | GT_int | GT_fg | GT_ctr "
                       f"| P_fg | P_ctr | P_int | Fused")
            log_images.append(wandb.Image(combined, caption=caption))

        wandb.log({"val_samples": log_images}, commit=False)

    # ------------------------------------------------------------------ #
    #  Inference
    # ------------------------------------------------------------------ #
    def inference_dataset(self, dataset_name: str, data_loader, output_dir):
        self.model.eval()
        self.logger.info(f"开始推理 {dataset_name} 数据集...")

        dataset = data_loader.dataset
        original_target_size = None
        if isinstance(dataset, torch.utils.data.ConcatDataset):
            for ds in dataset.datasets:
                if hasattr(ds, "_target_size"):
                    if original_target_size is None:
                        original_target_size = ds._target_size
                    ds._target_size = None
        elif hasattr(dataset, "_target_size"):
            original_target_size = dataset._target_size
            dataset._target_size = None

        pad_width = 128

        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                processed = self.prepare_data(batch)
                inputs = processed["input"].to(self.device)

                inputs_padded = F.pad(
                    inputs,
                    (pad_width, pad_width, pad_width, pad_width),
                    mode="reflect",
                )

                raw = net_utils.run_net_tiled(
                    self.model, inputs_padded,
                    batch_size=data_loader.batch_size,
                    augment=False, tile_overlap=0.1, bsize=256,
                )

                if raw.ndim == 4:
                    raw = raw[:, pad_width:-pad_width, pad_width:-pad_width, :]
                elif raw.ndim == 3:
                    raw = raw[pad_width:-pad_width, pad_width:-pad_width, :]

                pred_sigmoid = expit(raw)
                fused = self._fuse_predictions_np(pred_sigmoid)
                self.save_inference_results(batch, fused, output_dir, batch_idx)

        self.logger.info(f"{dataset_name} 数据集推理完成")

    def save_inference_results(self, batch: Dict[str, Any],
                               predictions: np.ndarray,
                               output_dir, batch_idx: int):
        import cv2
        from pathlib import Path

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = batch.get("image_path", [])
        if not image_paths:
            self.logger.warning(f"批次 {batch_idx} 没有图像路径信息")
            return

        mask = (np.clip(predictions, 0.0, 1.0) * 255).astype(np.uint8)

        for i, image_path in enumerate(image_paths):
            original_name = Path(image_path).stem
            if isinstance(mask, torch.Tensor):
                arr = mask[i].cpu().numpy()
            else:
                arr = mask[i]

            arr = arr.transpose(2, 0, 1)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]

            cv2.imwrite(str(output_dir / f"{original_name}.tif"), arr)
            self.logger.info(f"已保存: {original_name}.tif")








model:
  name: "UnetModel"
  n_channels: 3        
  n_classes: 3          # 3-head: fg / center / intensity
  bilinear: true
  device: "cuda"

data:
  type: "csv"

csv:

  # csv_path: "/mnt/disk2/Dataset/csv_dataset/A172_0209.csv"       # flows2_path
  # csv_path: "/mnt/disk2/labeled_dataset/20251229/crop_data_1408.csv"
  # csv_path: "/mnt/disk2/Dataset/csv_dataset/temp_data_0202.csv"

  csv_path: "/home/wsy_cellspace/data/aux_dataset_nuc.csv"

  image_key: "image_path"      # CSV中图像路径的列名
  target_key: "flows_path"      # CSV中标签路径的列名
  weight_key: "sample_weight"  # CSV中样本权重的列名（可选，如果不存在则使用统一权重）
  data_root: ""
  label_type: "flow"  # 可选值: "mask"（掩码）或 "flow_labels/flow"
  imread_flag: -1  
  repeat: 1

  # 筛选配置（可选，用于过滤CSV中的特定数据）
  # filter_config:
  #   cell_type: ["mEC-25", "A172", "A549"]           # 筛选特定细胞类型
  #   source: ["finetune", "train"] # 筛选多个来源（支持列表）
  #   condition: "control"          # 筛选特定条件

# 只针对normalize_img
preprocessing:
  normalize: true
  invert: false

# 针对random_rotate_and_resize(augment)
transform:
  target_size: [256, 256]
  enable_augmentation: true
  scale_range: 1.0
  rescale: null
  do_flip: true
  rotate: true
  invert: false
  skip_file_check: true              # 跳过文件存在性检查，提升训练/推理速度（确保文件已存在）

# 缓存配置（优化IO效率）
cache:
  enabled: true                      # 是否启用LRU图像缓存，repeat>1时强烈建议启用
  maxsize: 1000                      # 缓存最大条目数
  memory_mb: 2048                    # 缓存最大内存(MB)

# 训练参数
training:
  epochs: 150
  batch_size: 4
  accumulation_steps: 2
  epoch_samples: 6400                  # 每epoch采样总基数N，每个cell_type采样 N×sample_weight 个样本
                                       # 若cell_type样本不足则有放回重复采样，配合数据增强保证多样性
                                       # 设为null则回退到旧逻辑（sample_weight×该cell_type样本数）
  
  # 混合精度训练（二选一，bfloat16优先）
  use_bfloat16: true                 # bfloat16混合精度，数值稳定，推荐使用
  use_amp: false                     # fp16混合精度（需要GradScaler），与bfloat16互斥
  
  # 梯度优化
  max_grad_norm: null                 # 梯度裁剪，建议值：1.0-5.0，有助于稳定训练
  
  # torch.compile加速（PyTorch 2.0+）
  use_compile: false                 # 是否启用torch.compile加速，首次编译较慢
  compile_mode: "reduce-overhead"    # 编译模式: "default", "reduce-overhead", "max-autotune"
  
  # EMA配置（提升模型泛化能力，验证时使用EMA模型通常能获得1-2%的精度提升）
  ema:
    enabled: false                   # 是否启用EMA
    decay: 0.999                     # 衰减率，推荐0.999-0.9999
    warmup_steps: 100                # warmup步数，在此期间decay线性增加
    update_after_step: 0             # 在此步数后开始EMA更新
  
  # DataLoader 性能优化参数
  num_workers: 4                     # 数据加载工作进程数，建议4-8，不超过CPU核心数
  prefetch_factor: 2                 # 每个worker预取的批次数，建议值：2-4
  persistent_workers: true           # 是否保持worker进程存活，训练时建议True
  
  # LoRA微调配置（可选）
  lora:
    enabled: false                    # 是否启用LoRA微调
    r: 16                            # LoRA rank，控制适配器的大小（推荐4-16）
    lora_alpha: 32                   # LoRA alpha，控制缩放因子（通常设为r的2倍）
    target_modules:                  # 目标模块列表
      - "qkv"
      - "attn.proj"
      - 'lin1'
      - 'lin2'
    lora_dropout: 0.1                # LoRA dropout率
    bias: "all"                      # bias处理: "none", "all", "lora_only"
    modules_to_save: ["out"]
  
  optimizer:
    type: "adamw"
    lr: 0.00001
    weight_decay: 0.01
    betas: [0.9, 0.999]

lr_scheduler:
  enabled: true
  type: "linear_warmup_cosine_decay"
  config:
    warmup_epochs: 10       # 线性 warmup 轮数；学习率从 warmup_start_lr 升到 target_lr
    max_epochs: 150         # 与 training.epochs 一致；超过后学习率保持 min_lr
    min_lr: 0.000025            

# 验证配置
validation:
  frequency: 1  
  validate_train: false  
  validate_val: true

# 早停配置
early_stopping:
  enabled: true  
  patience: 50   
  min_delta: 0.0005  
  monitor: "loss" 
  mode: "min"     

seed: null 

# 检查点配置
checkpoint:
  enabled: true
  save_dir: "/home/wsy_cellspace/data/checkpoint/unet_second_stage/0415" 
  save_frequency: 10  
  save_best: true  
  max_checkpoints: 20
  iou_threshold: 0.5  

  monitor: "loss"   
  monitor_mode: "min" 

  load_checkpoint:
    enabled: true
    path: "/home/wsy_cellspace/data/checkpoint/unet_first_stage/0414/best_model.pth"
    # path: "/mnt/disk2/Dataset/checkpoint/unet/szbl_0210/best_model.pth"

    model_weights: true           # 模型权重 state_dict
    optimizer_state: false         # 优化器状态（恢复训练才开）
    lr_scheduler_state: false     # 学习率调度器状态（恢复训练才开）
    resume_epoch: false


# Pipeline配置
pipeline:
  type: "w_unet"
  config:
    diameter: 30.0
    flow_threshold: 0.4
    cellprob_threshold: 0.0
    normalize: true
    min_size: 15
    stitch_threshold: 0.0

    # --- ensemble 融合系数 ---
    flows_blend_alpha_init: 0.5

    # --- 3-head loss 权重 ---
    loss_weight_fg: 0.45
    loss_weight_center: 0.20
    loss_weight_intensity: 0.25
    loss_weight_corr: 0.10

    # --- target 生成参数 ---
    fg_thresh_low: 0.08          # 低于此值 → 背景
    fg_thresh_high: 0.35         # 高于此值 → 前景
    center_peak_thresh: 0.3      # 局部峰值最低强度
    center_pool_size: 11         # max-pool 窗口大小
    center_sigma: 3.0            # 中心高斯热图 sigma

    # --- 非对称回归 ---
    fp_penalty: 2.5              # 过预测惩罚倍率 (pred > target)

    # --- 推理融合 (3ch → 1ch) ---
    fusion_fg_power: 1.5         # p_fg 的指数，越大背景压制越强
    fusion_intensity_weight: 0.8
    fusion_center_weight: 0.2

# 可视化配置（可选）
visualization:
  enabled: true
  type: "wandb"
  log_frequency: 1
  log_images: true
  log_metrics: true
  max_images: 8                      
  train_visual_images: 4             
  val_visual_images: 8               
  test_visual_images: 4              

# WandB配置
wandb:
  enabled: true                      
  project: "unet_second_stage"
  name: "0415"
  entity: "crxc"
  tags: ["unet"]

inference:
  output_dir: "/home/wsy_cellspace/data/results"
  datasets:
    train: false
    val: false
    test: false
  # 级联ensemble配置：数据先经过model1，model1的输出再经过cellpose
  ensemble:
    enabled: true
    model1_type: "cellpose"            # 前置模型类型，通过工厂函数创建（如unet、deeplab等）
    model1_path: "/home/wsy_cellspace/data/cpsam"                # 前置模型权重路径
