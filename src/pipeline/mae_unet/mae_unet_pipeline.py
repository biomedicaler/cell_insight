"""
MAE-UNet 预训练 Pipeline：patch 随机遮挡输入；损失为 masked patch MSE。
支持 norm_pix_loss（每 patch 归一化后再算 MSE，更关注结构而非亮度）。
训练/验证调用 model.forward_mae；推理可用 model.forward 整图前向。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import wandb

from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("mae_unet")
class MaeUnetPipeline(BasePipeline):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        pc = config.get("pipeline", {}).get("config", {})
        self.normalize_input = pc.get("normalize_input", False)

        model_cfg = config.get("model", {})
        self.img_size = int(model_cfg.get("img_size", 256))
        self.patch_size = int(model_cfg.get("patch_size", 16))
        self.norm_pix_loss = bool(model_cfg.get("norm_pix_loss", False))
        self.target_first_channel_only = bool(
            model_cfg.get("reconstruction_target_first_channel_only", False)
        )

        self.wandb_config = config.get("wandb", {})
        self.enable_wandb_logging = self.wandb_config.get("enabled", False)
        self.wandb_run = None
        self.epoch_start_time = None
        self.visualization_config = config.get("visualization", {})
        vis_cfg = self.visualization_config
        self.vis_max_images = max(
            1,
            int(
                vis_cfg.get(
                    "max_images",
                    vis_cfg.get("val_visual_images", 4),
                )
            ),
        )
        self.vis_log_frequency = max(1, int(vis_cfg.get("log_frequency", 1)))
        self._last_loss_dict: Optional[Dict[str, torch.Tensor]] = None

    def _should_log_mae_images(self) -> bool:
        if not self.enable_wandb_logging:
            return False
        vis = self.visualization_config
        if not vis.get("enabled", True):
            return False
        if not vis.get("log_images", True):
            return False
        try:
            return wandb.run is not None
        except Exception:
            return False

    def _should_log_mae_val_images_this_epoch(self) -> bool:
        if not self._should_log_mae_images():
            return False
        epoch = getattr(self, "epoch", 0)
        return (epoch + 1) % self.vis_log_frequency == 0

    @staticmethod
    def _chw_to_rgb_uint8(img_chw: torch.Tensor) -> np.ndarray:
        """[C,H,W] float → [H,W,3] uint8，按整体 min-max 拉到 0–255。"""
        x = img_chw.detach().float().cpu()
        c, h, w = x.shape
        if c == 1:
            g = x[0].numpy()
            lo, hi = float(g.min()), float(g.max())
            g = (g - lo) / (hi - lo + 1e-8)
            g = np.clip(g, 0.0, 1.0)
            u8 = (g * 255.0).astype(np.uint8)
            return np.stack([u8, u8, u8], axis=-1)
        rgb = x[: min(3, c)].numpy()
        if c < 3:
            pad = np.repeat(rgb[-1:], 3 - c, axis=0)
            rgb = np.concatenate([rgb, pad], axis=0)
        rgb = np.transpose(rgb[:3], (1, 2, 0))
        lo, hi = float(rgb.min()), float(rgb.max())
        rgb = (rgb - lo) / (hi - lo + 1e-8)
        rgb = np.clip(rgb, 0.0, 1.0)
        return (rgb * 255.0).astype(np.uint8)

    def _denormalize_pred(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """用 target 的 patch 统计量反归一化 pred（norm_pix_loss 可视化用）。"""
        B, C, H, W = target.shape
        p = self.patch_size
        target_p = self._patchify(target, p)
        mean = target_p.mean(dim=-1, keepdim=True)
        var = target_p.var(dim=-1, keepdim=True)
        pred_p = self._patchify(pred, p)
        pred_denorm = pred_p * (var + 1e-6).sqrt() + mean
        return self._unpatchify(pred_denorm, p, C, H, W)

    def _log_mae_wandb_strip(
        self,
        original: torch.Tensor,
        masked_input: torch.Tensor,
        pred_raw: torch.Tensor,
        inpainted: torch.Tensor,
        *,
        prefix: str,
        step: int,
    ) -> None:
        """横向拼接：原图 | mask 后输入 | 原始预测 | 修复拼接。"""
        n_vis = max(1, min(int(self.vis_max_images), original.shape[0]))

        log_images = []
        for i in range(n_vis):
            o = self._chw_to_rgb_uint8(original[i])
            m = self._chw_to_rgb_uint8(masked_input[i])
            p = self._chw_to_rgb_uint8(pred_raw[i])
            r = self._chw_to_rgb_uint8(inpainted[i])
            strip = np.concatenate([o, m, p, r], axis=1)
            caption = (
                f"{prefix} #{i}: Original | Masked | Pred | Inpainted"
            )
            log_images.append(wandb.Image(strip, caption=caption))

        try:
            wandb.log({f"{prefix}/reconstruction_strip": log_images}, step=step, commit=False)
        except Exception as e:
            logger.warning("wandb 记录 MAE 可视化失败: %s", e)

    def _init_wandb(self, mode: str = "train") -> None:
        if not self.enable_wandb_logging:
            return
        if self.wandb_run is not None:
            return
        try:
            base_project = self.wandb_config.get("project", "cellinsight")
            project_name = (
                f"{base_project}-inference" if mode == "inference" else base_project
            )
            self.wandb_run = wandb.init(
                project=project_name,
                name=self.wandb_config.get("name", None),
                tags=self.wandb_config.get("tags", []),
                config=self.config,
                entity=self.wandb_config.get("entity", None),
                reinit=True,
            )
            logger.info("wandb 初始化成功: %s", project_name)
        except Exception as e:
            logger.warning("wandb 初始化失败: %s", e)
            self.enable_wandb_logging = False

    def on_training_start(self, config: Dict[str, Any]) -> None:
        super().on_training_start(config)
        if self.enable_wandb_logging:
            self._init_wandb()

    def on_epoch_start(self, epoch: int) -> None:
        super().on_epoch_start(epoch)
        if self.enable_wandb_logging:
            self.epoch_start_time = time.time()

    def on_epoch_callback(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
    ) -> None:
        if not self.enable_wandb_logging or self.wandb_run is None:
            return
        epoch_time = None
        if self.epoch_start_time is not None:
            epoch_time = time.time() - self.epoch_start_time
        log_data: Dict[str, Any] = {
            "epoch": epoch,
            "learning_rate": self.get_current_lr(),
        }
        if "loss" in train_metrics:
            log_data["train_loss"] = train_metrics["loss"]
        if "loss" in val_metrics:
            log_data["val_loss"] = val_metrics["loss"]
        if epoch_time is not None:
            log_data["timing/epoch_time"] = epoch_time
        if self._last_loss_dict is not None:
            for k, v in self._last_loss_dict.items():
                val = v.item() if hasattr(v, "item") else float(v)
                log_data[f"loss_detail/{k}"] = val
        try:
            wandb.log(log_data, step=self.get_global_step())
        except Exception as e:
            logger.warning("wandb.log 失败: %s", e)

    def on_training_completion(self, final_results: Dict[str, Any]) -> None:
        super().on_training_completion(final_results)
        if self.enable_wandb_logging and self.wandb_run is not None:
            try:
                wandb.finish()
            except Exception as e:
                logger.warning("wandb.finish 失败: %s", e)
            finally:
                self.wandb_run = None

    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        image = data["image"]
        image = image.float().to(self.device)

        image = image[:, 0:1].contiguous()

        h, w = image.shape[-2:]
        if (h, w) != (self.img_size, self.img_size):
            image = F.interpolate(
                image,
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )

        return {
            "input": image,
            "targets": {"reconstruction_target": image},
        }

    @staticmethod
    def _patchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
        """(B, C, H, W) → (B, num_patches, patch_size**2 * C)"""
        B, C, H, W = x.shape
        p = patch_size
        gh, gw = H // p, W // p
        return (
            x.reshape(B, C, gh, p, gw, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(B, gh * gw, p * p * C)
        )

    @staticmethod
    def _unpatchify(x: torch.Tensor, patch_size: int, C: int, H: int, W: int) -> torch.Tensor:
        """(B, num_patches, patch_size**2 * C) → (B, C, H, W)"""
        B = x.shape[0]
        p = patch_size
        gh, gw = H // p, W // p
        return (
            x.reshape(B, gh, gw, p, p, C)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(B, C, H, W)
        )

    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, Any],
    ) -> torch.Tensor:
        pred = predictions["pred"]
        target = targets["reconstruction_target"]
        pixel_mask = predictions.get("pixel_mask")

        if pred.shape != target.shape:
            raise ValueError(
                f"pred 与 reconstruction_target 形状不一致: {tuple(pred.shape)} vs "
                f"{tuple(target.shape)}；请检查 model.out_channels 与 "
                f"reconstruction_target_first_channel_only 配置。"
            )

        B, C, H, W = target.shape
        p = self.patch_size

        if self.norm_pix_loss and pixel_mask is not None and H % p == 0 and W % p == 0:
            target_p = self._patchify(target, p)
            pred_p = self._patchify(pred, p)

            mean = target_p.mean(dim=-1, keepdim=True)
            var = target_p.var(dim=-1, keepdim=True)
            target_p = (target_p - mean) / (var + 1e-6).sqrt()

            patch_mask = F.avg_pool2d(pixel_mask, p).reshape(B, -1)

            loss_per_patch = ((pred_p - target_p) ** 2).mean(dim=-1)
            mask_sum = patch_mask.sum().clamp_min(1.0)
            loss_masked = (loss_per_patch * patch_mask).sum() / mask_sum

            vis_patch = 1.0 - patch_mask
            vis_sum = vis_patch.sum().clamp_min(1.0)
            loss_visible = (loss_per_patch * vis_patch).sum() / vis_sum
            loss_global = loss_per_patch.mean()
        else:
            diff_sq = (pred - target) ** 2
            if pixel_mask is not None:
                mask_sum = pixel_mask.sum().clamp_min(1.0)
                vis_mask = 1.0 - pixel_mask
                vis_sum = vis_mask.sum().clamp_min(1.0)
                loss_masked = (diff_sq * pixel_mask).sum() / mask_sum
                loss_visible = (diff_sq * vis_mask).sum() / vis_sum
            else:
                loss_masked = diff_sq.mean()
                loss_visible = diff_sq.mean()
            loss_global = diff_sq.mean()

        loss = loss_masked + 0.1 * loss_visible

        self._last_loss_dict = {
            "loss_total": loss.detach(),
            "loss_masked_mse": loss_masked.detach(),
            "loss_visible_mse": loss_visible.detach(),
            "loss_global_mse": loss_global.detach(),
        }
        if pixel_mask is not None:
            self._last_loss_dict["pred_mask_mean"] = (
                (pred * pixel_mask).sum() / pixel_mask.sum().clamp_min(1.0)
            )
            self._last_loss_dict["target_mask_mean"] = (
                (target * pixel_mask).sum() / pixel_mask.sum().clamp_min(1.0)
            )

        return loss

    def train_step(self, batch_data: Dict[str, Any]) -> Dict[str, Any]:
        processed = self.prepare_data(batch_data)
        x = processed["input"]
        targets = processed["targets"]

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.amp.autocast(
            device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
        ):
            out = self.model.forward_mae(x)
            loss = self.compute_loss(out, targets)

        return {
            "loss_tensor": loss,
            "predictions": out["pred"].detach(),
        }

    def validate_epoch(self, val_loader, use_ema: bool = True, split: str = "val") -> Dict[str, float]:
        ema_applied = False
        if use_ema and self.ema is not None:
            self.ema.apply_shadow()
            ema_applied = True

        self.model.eval()
        total = 0.0
        n_batches = 0

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        do_vis = split == "val" and self._should_log_mae_val_images_this_epoch()
        k = self.vis_max_images
        reservoir: List[Dict[str, torch.Tensor]] = []
        rng = np.random.default_rng()
        sample_count = 0

        with torch.no_grad():
            for batch in val_loader:
                processed = self.prepare_data(batch)
                x = processed["input"]
                targets = processed["targets"]
                with torch.amp.autocast(
                    device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
                ):
                    out = self.model.forward_mae(x)
                    loss = self.compute_loss(out, targets)
                total += loss.item()
                n_batches += 1

                if do_vis and "masked_input" in out:
                    xf = x.float()
                    mi = out["masked_input"].float()
                    pr = out["pred"].float()
                    pm = out["pixel_mask"].float()
                    B = xf.shape[0]
                    for i in range(B):
                        sample_count += 1
                        item = {
                            "x": xf[i].detach().cpu(),
                            "masked": mi[i].detach().cpu(),
                            "pred": pr[i].detach().cpu(),
                            "pixel_mask": pm[i].detach().cpu(),
                        }
                        if len(reservoir) < k:
                            reservoir.append(item)
                        else:
                            j = int(rng.integers(1, sample_count + 1))
                            if j <= k:
                                reservoir[j - 1] = item

        if ema_applied:
            self.ema.restore()

        if do_vis and reservoir:
            x_vis = torch.stack([s["x"] for s in reservoir], dim=0)
            m_vis = torch.stack([s["masked"] for s in reservoir], dim=0)
            p_vis = torch.stack([s["pred"] for s in reservoir], dim=0)
            pm_vis = torch.stack([s["pixel_mask"] for s in reservoir], dim=0)
            if self.norm_pix_loss:
                p_denorm = self._denormalize_pred(p_vis, x_vis)
                inpaint_vis = x_vis * (1.0 - pm_vis) + p_denorm * pm_vis
            else:
                inpaint_vis = x_vis * (1.0 - pm_vis) + p_vis * pm_vis
            self._log_mae_wandb_strip(
                x_vis,
                m_vis,
                p_vis,
                inpaint_vis,
                prefix="mae_val",
                step=self.get_global_step(),
            )

        avg = total / n_batches if n_batches > 0 else 0.0
        return {"loss": avg}

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        return {"predictions": predictions.detach()}

    def inference_dataset(
        self,
        dataset_name: str,
        data_loader,
        output_dir,
    ) -> None:
        """可选：跑一轮 MAE 重建并记录平均 loss。"""
        self.model.eval()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in data_loader:
                processed = self.prepare_data(batch)
                x = processed["input"]
                targets = processed["targets"]
                with torch.amp.autocast(
                    device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
                ):
                    out = self.model.forward_mae(x)
                    loss = self.compute_loss(out, targets)
                total_loss += loss.item()
                n_batches += 1

        avg = total_loss / n_batches if n_batches > 0 else 0.0
        self.logger.info("[%s] MAE-UNet 平均重建损失: %.6f", dataset_name, avg)
