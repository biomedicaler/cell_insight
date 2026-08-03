"""
unet等输入、输出、损失都一致的模型 Pipeline (GPU优化版)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
import logging
from piq import SSIMLoss, ssim, psnr
import wandb
import time
import numpy as np
from scipy.special import expit
from src.utils.transforms import normalize_img

logger = logging.getLogger(__name__)


@register_pipeline("w_unet")
class UnetPipeline(BasePipeline):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        pipeline_config = config.get("pipeline", {}).get("config", {})
        
        self.normalize = pipeline_config.get("normalize", True)
        self.l1_loss_fn = nn.SmoothL1Loss(beta=1.0).to(self.device)
        self.l2_loss_fn = nn.MSELoss().to(self.device)
        
        self.flows_loss_weight = pipeline_config.get("flows_loss_weight", 1.0)
        init_alpha = float(pipeline_config.get("flows_blend_alpha_init", 0.5))
        init_alpha = min(max(init_alpha, 1e-4), 1.0 - 1e-4)
        init_ratio = init_alpha / (1.0 - init_alpha)
        self.alpha_logit = nn.Parameter(
            torch.log(torch.tensor(init_ratio, device=self.device, dtype=torch.float32))
        )

        self.wandb_config = config.get("wandb", {})
        self.enable_wandb_logging = self.wandb_config.get("enabled", True)
        self.wandb_run = None
        self.epoch_start_time = None
        self._last_loss_dict = None

    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        准备数据：将数据移动到 GPU 并转换类型
        支持 ensemble 模式：当 label_type 为 "flow_labels" 或 "flows" 时，处理 nuc_mask 和 flows
        """
        image = data["image"]
        label = data["label"]
        label_type = data.get("label_type", "mask")

        label_type_str = (
            label_type[0] if isinstance(label_type, (list, tuple)) else label_type
        )

        if label.dtype != torch.float32:
            label = label.float()
        # dataloader 将单通道 phase 重复为 RGB；训练/推理仅需真实 phase（首通道）
        if image.ndim == 4 and image.shape[1] > 1:
            image = image[:, 0:1, :, :]
        image = image.to(self.device, non_blocking=True)
        label = label.to(self.device, non_blocking=True)
        
        if self.ensemble_enabled and label_type_str in ["flow_labels", "flows"]:
            nuc_mask = label[:, 0:1]
            flows = label[:, 1:3]
            nuc_mask = self._normalize99_torch(nuc_mask)
            targets = {"mask": nuc_mask, "flows": flows, "input": image}
        else:
            if self.normalize:
                pass
            targets = {"mask": label}
        
        return {"input": image, "targets": targets}
    
    def _normalize99_torch(self, tensor: torch.Tensor, lower: float = 0.6, upper: float = 0.99) -> torch.Tensor:
        tensor = tensor.float()
        B = tensor.shape[0]
        flat_tensor = tensor.view(B, -1)
        q = torch.tensor([lower, upper], device=tensor.device, dtype=torch.float32)
        quantiles = torch.quantile(flat_tensor, q, dim=1)
        p_lower = quantiles[0]  # [B]
        p_upper = quantiles[1]  # [B]
        diff = p_upper - p_lower  # [B]
        diff = torch.where(diff < 1e-6, torch.ones_like(diff), diff)  # [B]
        p_lower = p_lower.view(B, 1, 1, 1)
        diff = diff.view(B, 1, 1, 1)
        normalized = (tensor - p_lower) / diff
        normalized = torch.clamp(normalized, 0.0, 1.0)
        return normalized
    
    def _normalize99(self, array: np.ndarray, lower: float = 0.1, upper: float = 0.99) -> np.ndarray:
        array = array.astype(np.float32)
        if array.ndim == 3:
            array = array[..., np.newaxis]
        B = array.shape[0]
        flat_array = array.reshape(B, -1)
        quantiles = np.quantile(flat_array, [lower, upper], axis=1)
        p_lower = quantiles[0]  # [B]
        p_upper = quantiles[1]  # [B]
        diff = p_upper - p_lower  # [B]
        diff = np.where(diff < 1e-6, np.ones_like(diff), diff)
        p_lower = p_lower.reshape(B, 1, 1, 1)
        diff = diff.reshape(B, 1, 1, 1)
        normalized = (array - p_lower) / diff
        normalized = np.clip(normalized, 0.0, 1.0)
        
        return normalized
    
    def log_minmax_normalize_torch(self, tensor, lower=0.1, upper=0.99):
        tensor = tensor.float()
        log_tensor = torch.log1p(tensor)
        B = log_tensor.shape[0]
        flat_tensor = log_tensor.view(B, -1)
        q = torch.tensor([lower, upper], device=tensor.device, dtype=torch.float32)
        quantiles = torch.quantile(flat_tensor, q, dim=1)
        p_lower = quantiles[0]
        p_upper = quantiles[1]
        diff = p_upper - p_lower
        diff = torch.where(diff < 1e-6, torch.ones_like(diff), diff)
        p_lower = p_lower.view(B, 1, 1, 1)
        diff = diff.view(B, 1, 1, 1)
        normalized = (log_tensor - p_lower) / diff
        normalized = torch.clamp(normalized, 0.0, 1.0)
        
        return normalized
    

    def _pcc_loss_robust(self, pred, target):
        B, C, H, W = pred.shape
        pred_flat = pred.view(B * C, -1)
        target_flat = target.view(B * C, -1)
        pred_mean = pred_flat.mean(dim=1, keepdim=True)
        target_mean = target_flat.mean(dim=1, keepdim=True)
        pred_centered = pred_flat - pred_mean
        target_centered = target_flat - target_mean
        numerator = (pred_centered * target_centered).sum(dim=1) 
        pred_var_n = (pred_centered ** 2).sum(dim=1)
        target_var_n = (target_centered ** 2).sum(dim=1)
        denominator = torch.sqrt(pred_var_n) * torch.sqrt(target_var_n)
        eps = 1e-8
        valid_mask = denominator > eps
        pcc = numerator[valid_mask] / (denominator[valid_mask] + eps)
        if pcc.numel() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        loss = (1.0 - pcc).mean()
        
        return loss
    
    def _masked_pcc_loss(self, pred, target, threshold=0.1):
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        mask_indices = target_flat > threshold
        if mask_indices.sum() < 2:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        pred_masked = pred_flat[mask_indices]
        target_masked = target_flat[mask_indices]
        v_pred = pred_masked - pred_masked.mean()
        v_target = target_masked - target_masked.mean()
        numerator = (v_pred * v_target).sum()
        denominator = torch.sqrt((v_pred ** 2).sum()) * torch.sqrt((v_target ** 2).sum())
        eps = 1e-8
        if denominator < eps:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
            
        pcc = numerator / denominator
        return 1.0 - pcc

    def _charbonnier_loss(self, diff: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        return torch.sqrt(diff * diff + eps * eps)

    def _quantile_normalize_torch(
        self,
        tensor: torch.Tensor,
        lower: float = 0.01,
        upper: float = 0.995,
    ) -> torch.Tensor:
        B, C = tensor.shape[:2]
        flat = tensor.reshape(B, C, -1)
        q = torch.tensor([lower, upper], device=tensor.device, dtype=torch.float32)
        quantiles = torch.quantile(flat.float(), q, dim=-1)
        p_low = quantiles[0].view(B, C, 1, 1)
        p_high = quantiles[1].view(B, C, 1, 1)
        scale = (p_high - p_low).clamp_min(1e-6)
        return ((tensor - p_low) / scale).clamp(0.0, 1.0)

    def _sobel_magnitude(self, tensor: torch.Tensor) -> torch.Tensor:
        C = tensor.shape[1]
        kernel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=tensor.device,
            dtype=tensor.dtype,
        ).view(1, 1, 3, 3)
        kernel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            device=tensor.device,
            dtype=tensor.dtype,
        ).view(1, 1, 3, 3)
        kernel_x = kernel_x.repeat(C, 1, 1, 1)
        kernel_y = kernel_y.repeat(C, 1, 1, 1)
        grad_x = F.conv2d(tensor, kernel_x, padding=1, groups=C)
        grad_y = F.conv2d(tensor, kernel_y, padding=1, groups=C)
        return torch.sqrt(grad_x * grad_x + grad_y * grad_y + 1e-6)

    def new_loss(self, y_pred: torch.Tensor, y_gt: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        面向 noisy 核荧光 GT 的单输出 loss。

        仍然只监督同一张 y_pred，但从全局强度、核区域、结构边界和背景抑制
        四个角度计算 loss，避免 MSE 把脏背景、曝光不均和异常亮点等权拟合。
        """
        if y_pred.ndim == 3:
            y_pred = y_pred.unsqueeze(1)
        if y_gt.ndim == 3:
            y_gt = y_gt.unsqueeze(1)

        pred = torch.relu(y_pred.float())
        gt = y_gt.float()
        if pred.shape[-2:] != gt.shape[-2:]:
            gt = F.interpolate(gt, size=pred.shape[-2:], mode="bilinear", align_corners=False)

        with torch.no_grad():
            h, w = gt.shape[-2:]
            min_hw = min(h, w)
            if min_hw >= 7:
                bg_kernel = min(31, min_hw if min_hw % 2 == 1 else min_hw - 1)
                bg_kernel = max(7, bg_kernel)
                pad = bg_kernel // 2
                background = F.avg_pool2d(
                    F.pad(gt, (pad, pad, pad, pad), mode="reflect"),
                    kernel_size=bg_kernel,
                    stride=1,
                )
                gt_bg_removed = (gt - background).clamp_min(0.0)
            else:
                gt_bg_removed = gt.clamp_min(0.0)

            gt_clean = self._quantile_normalize_torch(gt_bg_removed).detach()
            nucleus_soft = gt_clean.clamp(0.0, 1.0).sqrt().detach()
            bg_soft = (1.0 - nucleus_soft).detach()

        robust_diff = self._charbonnier_loss(pred - gt_clean)
        loss_global = robust_diff.mean()

        nucleus_weight = 0.25 + 1.75 * nucleus_soft
        loss_nucleus = (robust_diff * nucleus_weight).sum() / nucleus_weight.sum().clamp_min(1.0)

        pred_edge = self._sobel_magnitude(pred)
        gt_edge = self._sobel_magnitude(gt_clean)
        loss_edge = self._charbonnier_loss(pred_edge - gt_edge).mean()

        bg_tolerance = 0.05
        loss_background = (
            bg_soft * F.relu(pred - bg_tolerance).pow(2)
        ).sum() / bg_soft.sum().clamp_min(1.0)

        total_loss = (
            1.0 * loss_global
            + 2.0 * loss_nucleus
            + 0.2 * loss_edge
            + 0.1 * loss_background
        )

        return {
            "total_loss": total_loss,
            "loss_global": loss_global,
            "loss_nucleus": loss_nucleus,
            "loss_edge": loss_edge,
            "loss_background": loss_background,
        }
    

    def _loss_fn_seg(self, inputs, targets, skip_normalize=False):
        """
        组合 Loss: Weighted L1 (Pixel) + Gradient Loss (Structure) + SSIM Loss
        Args:
            inputs: [B, 1, H, W] Logits (未经过 Sigmoid)
            targets: [B, 1, H, W] 目标值
            skip_normalize: 是否跳过归一化（ensemble 模式下 targets 已归一化）
        Returns:
            dict: 包含各个loss组件的字典
        """
        pred_sigmoid = torch.relu(inputs)
        
        if skip_normalize:
            targets_norm = targets
        else:
            with torch.no_grad():
                targets_norm = self._normalize99_torch(targets)
            targets_norm = targets_norm.detach() 
        
        weights = torch.where(
            targets_norm > 0.2, 
            torch.tensor(1.0, device=targets_norm.device), 
            torch.tensor(0.1, device=targets_norm.device)
        )
        # 加权mseloss在finetune中效果更好
        loss_pixel = (weights * ((pred_sigmoid - targets_norm) ** 2)).mean()

        # 不加权mseloss + pccloss 在pre-trained中效果更好
        # loss_pixel = self.l2_loss_fn(pred_sigmoid, targets_norm)
        # loss_pcc = self._pcc_loss_robust(pred_sigmoid, targets_norm)

        loss_grad = torch.tensor(0.0)
        loss_ssim = torch.tensor(0.0)

        # total_loss = loss_pixel + 0.1 * loss_pcc
        total_loss = loss_pixel
        
        return {
            "total_loss": total_loss,
            "loss_pixel": loss_pixel,
            "loss_grad": loss_grad,
            "loss_ssim": loss_ssim
        }

    def compute_loss(self, outputs: torch.Tensor, targets: Dict) -> torch.Tensor:
        """
        计算损失
        如果启用了 ensemble，除了计算 output 与 nuc_mask 的 loss，还会计算 flows loss
        """
        mask_target = targets["mask"]
        is_ensemble_mode = self.ensemble_enabled and "flows" in targets
        loss_dict = self._loss_fn_seg(outputs, mask_target, skip_normalize=is_ensemble_mode)
        if is_ensemble_mode and self.model1 is not None:
            flows_target = targets["flows"]  
            inputs = targets.get("input", None)
            if inputs is None:
                logger.warning("无法获取 inputs，跳过 flows loss 计算")
                self._last_loss_dict = loss_dict
                return loss_dict["total_loss"]
            log_out = torch.relu(outputs)
            phase = inputs[:, 0:1, :, :]
            zeros_ch = torch.zeros_like(phase)
            model1_input = torch.cat(
                [phase, 0.5 * log_out, zeros_ch],
                dim=1,
            )
            
            self.model1.eval()
            pred_outputs = self.model1(model1_input)
            pred_flows = pred_outputs[:, 0:2, :, :]
            loss_flows = self.l2_loss_fn(pred_flows, 5*flows_target)
            loss_dict["loss_flows"] = loss_flows
            loss_dict["total_loss"] = loss_dict["total_loss"] +  0.1 * loss_flows
        
        self._last_loss_dict = loss_dict
        return loss_dict["total_loss"]
    
    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        """后处理预测结果（最小实现，仅返回原始预测值）
        
        Args:
            predictions: 模型预测结果 [B, 1, H, W]（或模型定义的通道数）
            
        Returns:
            Dict[str, Any]: 包含原始预测值的字典
        """
        return {
            "predictions": predictions.detach(),
        }
    
    def inference_dataset(self, dataset_name: str, data_loader, output_dir):
        pass


    def _init_wandb(self, mode: str = "train"):
        """初始化 wandb run。mode 与 BasePipeline.run_inference 一致：inference 时使用 {project}-inference。"""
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
            # 必须用 `is`：对 nn.Parameter/tensor 使用 `in` 会走 ==，得到布尔张量再转 bool 会报错
            alpha = self.alpha_logit
            in_optimizer = any(
                any(p is alpha for p in pg.get("params", []))
                for pg in self.optimizer.param_groups
            )
            if not in_optimizer:
                opt_config = self.training_config.get("optimizer", {})
                lr = opt_config.get("lr", 0.001)
                weight_decay = opt_config.get("weight_decay", 0.0001)
                self.optimizer.add_param_group(
                    {"params": [self.alpha_logit], "lr": lr, "weight_decay": weight_decay}
                )
                logger.info("已将 ensemble 通道融合系数 alpha_logit 加入优化器（与主模型相同 lr）")

    def on_training_start(self, config: Dict[str, Any]):
        """训练开始"""
        super().on_training_start(config)
        if self.enable_wandb_logging:
            self._init_wandb()
        
        # ensemble 模式下冻结 model 的 encoder 部分
        # if self.ensemble_enabled:
        #     self._freeze_encoder()

    def _freeze_encoder(self):
        """冻结 UNet 模型的 encoder 部分（inc, down1-down4）"""
        encoder_patterns = ['inc', 'down1', 'down2', 'down3', 'down4']
        frozen_params = 0
        
        for name, param in self.model.named_parameters():
            if any(pattern in name for pattern in encoder_patterns):
                param.requires_grad = False
                frozen_params += param.numel()
        
        logger.info(f"✅ Ensemble模式: 已冻结 model encoder 部分 ({frozen_params:,} 参数)")
        
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"   Model 可训练参数: {trainable_params:,} / {total_params:,}")

    def on_epoch_start(self, epoch: int):
        """Epoch 开始"""
        super().on_epoch_start(epoch)
        if self.enable_wandb_logging:
            self.epoch_start_time = time.time()

    def on_epoch_callback(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]):
        if not self.enable_wandb_logging or self.wandb_run is None:
            return

        epoch_time = None
        if self.epoch_start_time is not None:
            epoch_time = time.time() - self.epoch_start_time
        current_lr = self.get_current_lr() if hasattr(self, "get_current_lr") else 0.0
        global_step = self.get_global_step() if hasattr(self, "get_global_step") else epoch

        log_data = {
            "epoch": epoch,
            "learning_rate": current_lr,
        }

        if "loss" in train_metrics:
            log_data["train_loss"] = train_metrics["loss"]
            log_data["train_metrics/loss"] = train_metrics["loss"]

        if "loss" in val_metrics:
            log_data["val_loss"] = val_metrics["loss"]
            log_data["val_metrics/loss"] = val_metrics["loss"]
            if "loss_grad" in val_metrics:
                log_data["val_metrics/loss_grad"] = val_metrics["loss_grad"]
            if "loss_ssim" in val_metrics:
                log_data["val_metrics/loss_ssim"] = val_metrics["loss_ssim"]
            if "loss_flows" in val_metrics:
                log_data["val_metrics/loss_flows"] = val_metrics["loss_flows"]

        if epoch_time is not None:
            log_data["timing/epoch_time"] = epoch_time

        if self.ensemble_enabled and hasattr(self, "alpha_logit"):
            with torch.no_grad():
                a = torch.sigmoid(self.alpha_logit).item()
            log_data["ensemble/flow_blend_alpha"] = a
            log_data["ensemble/flow_blend_alpha_logit"] = self.alpha_logit.item()

        wandb.log(log_data, step=global_step)

    def on_training_completion(self, final_results: Dict[str, Any]):
        """训练结束"""
        super().on_training_completion(final_results)
        if self.enable_wandb_logging and self.wandb_run is not None:
            try:
                wandb.finish()
                logger.info("✅ wandb会话已关闭")
            except Exception as e:
                logger.warning(f"关闭wandb会话失败: {e}")
            finally:
                self.wandb_run = None
        
    def validate_epoch(self, val_loader, use_ema: bool = True, split: str = "val") -> Dict[str, float]:
        ema_applied = False
        if use_ema and self.ema is not None:
            self.ema.apply_shadow()
            ema_applied = True
        
        self.model.eval()
        
        total_loss = 0.0
        total_loss_pixel = 0.0
        total_loss_grad = 0.0
        total_loss_ssim = 0.0
        total_loss_flows = 0.0
        num_batches_val = 0
        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16
    
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                processed = self.prepare_data(batch)
                inputs = processed["input"]
                targets = processed["targets"]
                mask_target_raw = targets["mask"]
                
                with torch.amp.autocast(device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype):
                    outputs = self.model(inputs) 
                    loss = self.compute_loss(outputs, targets)
                
                # ensemble 模式下 mask 已归一化，非 ensemble 模式需要归一化
                if self.ensemble_enabled and "flows" in targets:
                    target_vis = mask_target_raw  # 已归一化
                else:
                    target_vis = self.log_minmax_normalize_torch(mask_target_raw)
                total_loss += loss.item()
                if self._last_loss_dict is not None:
                    total_loss_pixel += self._last_loss_dict["loss_pixel"].item()
                    total_loss_grad += self._last_loss_dict["loss_grad"].item()
                    total_loss_ssim += self._last_loss_dict["loss_ssim"].item()
                    if "loss_flows" in self._last_loss_dict:
                        total_loss_flows += self._last_loss_dict["loss_flows"].item()
                num_batches_val += 1

                if batch_idx == 0 and self.enable_wandb_logging and wandb.run is not None:
                    # 输出不加sigmoid，需要归一化到0-1范围以便可视化
                    preds_vis = self._normalize_preds_for_vis(outputs)
                    self._log_validation_images(inputs, target_vis, preds_vis)

        if ema_applied:
            self.ema.restore()
        
        metrics = {
            "loss": total_loss / num_batches_val,
        }
        if num_batches_val > 0:
            metrics["loss_pixel"] = total_loss_pixel / num_batches_val
            metrics["loss_grad"] = total_loss_grad / num_batches_val
            metrics["loss_ssim"] = total_loss_ssim / num_batches_val
            if total_loss_flows > 0:
                metrics["loss_flows"] = total_loss_flows / num_batches_val
        return metrics

    def _normalize_preds_for_vis(self, preds: torch.Tensor) -> torch.Tensor:
        preds_relu = torch.relu(preds)
        preds_relu = self._normalize99_torch(preds_relu)
        
        return preds_relu
    
    def _log_validation_images(self, inputs, targets, preds):
        """
        记录验证图像到wandb
        Args:
            inputs: Phase图 [B, C, H, W]
            targets: 真实荧光 (已归一化到0-1) [B, 1, H, W]
            preds: 预测荧光 (已归一化到0-1) [B, 1, H, W]
        """
        n_vis = min(4, inputs.shape[0]) 
        
        log_images = []
        for i in range(n_vis):
            # 处理输入图像
            img_in = inputs[i].detach().cpu().float().numpy()
            if img_in.shape[0] == 1:
                img_in = img_in[0]
            else:
                img_in = img_in[0]  # 取第一个通道
            
            # 归一化输入图像到0-1
            img_in = (img_in - img_in.min()) / (img_in.max() - img_in.min() + 1e-6)

            # 处理ground truth和预测
            img_gt = targets[i, 0].detach().cpu().float().numpy()
            img_pred = preds[i, 0].detach().cpu().float().numpy()
            
            # 确保值在0-1范围内
            img_gt = np.clip(img_gt, 0.0, 1.0)
            img_pred = np.clip(img_pred, 0.0, 1.0)

            # 拼接图像: Phase | GT | Pred
            combined = np.concatenate([img_in, img_gt, img_pred], axis=1)
            combined = np.clip(combined, 0.0, 1.0)
            
            caption = f"Sample {i}: Phase | GT | Pred"
            log_images.append(wandb.Image(combined, caption=caption))
        
        wandb.log({"val_samples": log_images}, commit=False)


    def inference_dataset(self, dataset_name: str, data_loader, output_dir):
        self.model.eval()
        self.logger.info(f"开始推理 {dataset_name} 数据集...")
        dataset = data_loader.dataset
        target_size_states = []
        if isinstance(dataset, torch.utils.data.ConcatDataset):
            for ds in dataset.datasets:
                if hasattr(ds, '_target_size'):
                    target_size_states.append((ds, ds._target_size))
                    ds._target_size = None
        elif hasattr(dataset, '_target_size'):
            target_size_states.append((dataset, dataset._target_size))
            dataset._target_size = None

        pad_width = 128

        try:
            with torch.no_grad():
                for batch_idx, batch in enumerate(data_loader):
                    processed_data = self.prepare_data(batch)
                    inputs = processed_data["input"].to(self.device)

                    inputs_padded = torch.nn.functional.pad(
                        inputs,
                        pad=(pad_width, pad_width, pad_width, pad_width),
                        mode="reflect",
                    )

                    outputs = self.model(inputs_padded)
                    outputs = outputs[:, :, pad_width:-pad_width, pad_width:-pad_width]
                    predictions = outputs.permute(0, 2, 3, 1).cpu().numpy()

                    self.save_inference_results(batch, predictions, output_dir, batch_idx)
        finally:
            for ds, original_target_size in target_size_states:
                ds._target_size = original_target_size

        self.logger.info(f"{dataset_name} 数据集推理完成")

    def save_inference_results(
        self,
        batch: Dict[str, Any],
        predictions: Dict[str, Any],
        output_dir,
        batch_idx: int,
    ):
        import cv2
        from pathlib import Path

        # 确保输出目录存在
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 获取图像路径
        image_paths = batch.get("image_path", [])
        if not image_paths:
            self.logger.warning(f"批次 {batch_idx} 没有图像路径信息")
            return
        # predictions B, H, W, 1 ndarray (已经裁剪过padding)
        predictions = np.maximum(predictions, 0)
        cell_prob = self._normalize99(predictions)
        
        mask = ((cell_prob )*255).astype(np.uint8)

        # 只保存binary_mask
        for i, image_path in enumerate(image_paths):
            # 获取原图文件名（不含扩展名）
            original_name = Path(image_path).stem
            if isinstance(mask, torch.Tensor):
                mask_array = mask[i].cpu().numpy()
            else:
                mask_array = mask[i]

            mask_array = mask_array.transpose(2, 0, 1)
            # 处理维度
            if mask_array.ndim == 3 and mask_array.shape[0] == 1:
                mask_array = mask_array[0]  # 去掉通道维度
            # 使用原图文件名保存mask
            mask_filename = f"{original_name}.tif"
            cv2.imwrite(
                str(output_dir / mask_filename),
                mask_array,
            )

            self.logger.info(f"已保存mask: {mask_filename}")
