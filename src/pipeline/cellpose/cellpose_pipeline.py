"""
Cellpose Pipeline
专门处理Cellpose模型的Pipeline实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, List
import time

from src.utils.transforms import (
    build_pixel_degradation_batch_plan,
    random_pixel_degradation,
)
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
import logging


logger = logging.getLogger(__name__)


@register_pipeline("cellpose")
class CellposePipeline(BasePipeline):
    """Cellpose Pipeline - 需要流场数据"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        config = self.config
        # 从 pipeline.config 读取参数，如果没有则使用默认值
        pipeline_config = config.get("pipeline", {}).get("config", {})

        self.diameter = pipeline_config.get("diameter", 30.0)
        self.flow_threshold = pipeline_config.get("flow_threshold", 0.4)
        self.cellprob_threshold = pipeline_config.get("cellprob_threshold", 0.0)
        self.normalize = pipeline_config.get("normalize", True)
        self.min_size = pipeline_config.get("min_size", 15)
        self.max_size_fraction = pipeline_config.get("max_size_fraction", 0.4)
        self.niter = pipeline_config.get("niter", 200)
        self.stitch_threshold = pipeline_config.get("stitch_threshold", 0.0)
        self.do_3D = pipeline_config.get("do_3D", False)

        self.epoch_start_time = None

        # 可视化配置
        vis_config = config.get("visualization", {})
        self.vis_enabled = vis_config.get("enabled", False) and self.enable_wandb_logging
        self.vis_frequency = vis_config.get("log_frequency", 5)
        self.vis_max_images = int(
            vis_config.get(
                "max_images",
                vis_config.get("val_visual_images", 4),
            )
        )
        transform_cfg = config.get("transform", {})
        self._degradation_cfg = transform_cfg.get("degradation", {})
        self._degradation_batch_level = bool(self._degradation_cfg.get("batch_level", False))

        semantic_ignore_cfg = dict(
            pipeline_config.get("semantic_ignore_filter", {}) or {}
        )
        self.semantic_ignore_ratio_min = float(
            semantic_ignore_cfg.get("ratio_min", 0.5)
        )
        self.semantic_ignore_ratio_max = float(
            semantic_ignore_cfg.get("ratio_max", 1.1)
        )
        self.semantic_ignore_coverage_min = float(
            semantic_ignore_cfg.get("coverage_min", 0.9)
        )
        self.semantic_ignore_weight = float(
            semantic_ignore_cfg.get("ignore_weight", 0.1)
        )

        self._train_flows_loss_sum = 0.0
        self._train_cellprob_loss_sum = 0.0
        self._train_loss_count = 0
        self._val_flows_loss_sum = 0.0
        self._val_cellprob_loss_sum = 0.0
        self._val_loss_count = 0

    def _loss_fn_seg(
        self,
        lbl: torch.Tensor,
        y: torch.Tensor,
        device: torch.device,
        semantic_mask: Optional[torch.Tensor] = None,
        semantic_ignore_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Calculates the loss function between true labels lbl and prediction y.

        Args:
            lbl (torch.Tensor): True labels (cellprob, flowsY, flowsX) [B, 3, H, W].
            y (torch.Tensor): Predicted values (flowsY, flowsX, cellprob) [B, 3, H, W].
            device (torch.device): Device on which the tensors are located.

        Returns:
            torch.Tensor: Loss value.
        """
        criterion = nn.MSELoss(reduction="mean")

        # lbl: [mask, flow_y, flow_x]
        # y:   [pred_flow_y, pred_flow_x, pred_cellprob_logit]
        cell_mask = (lbl[:, -3:-2] > 0.5).to(y.dtype)
        veci = 5.0 * lbl[:, -2:]
        pred_flows = y[:, -3:-1]

        loss_mse = criterion(pred_flows, veci)
        loss_mse /= 2.0

        if semantic_mask is None:
            loss_bce = F.binary_cross_entropy_with_logits(y[:, -1], cell_mask[:, 0])
        else:
            semantic_mask = (semantic_mask > 0.5).to(
                device=y.device, dtype=torch.bool
            )
            if semantic_mask.ndim != 4 or semantic_mask.shape[1] != 1:
                raise ValueError(
                    f"semantic_mask should be [B,1,H,W], got {tuple(semantic_mask.shape)}"
                )
            if semantic_mask.shape[0] != cell_mask.shape[0]:
                raise ValueError(
                    "semantic_mask batch size does not match cell_mask: "
                    f"{semantic_mask.shape[0]} vs {cell_mask.shape[0]}"
                )
            if semantic_mask.shape[-2:] != cell_mask.shape[-2:]:
                semantic_mask = F.interpolate(
                    semantic_mask.float(),
                    size=cell_mask.shape[-2:],
                    mode="nearest",
                ).to(dtype=torch.bool)
            if semantic_ignore_valid is None:
                semantic_ignore_valid = torch.ones(
                    (cell_mask.shape[0], 1, 1, 1),
                    device=y.device,
                    dtype=torch.bool,
                )
            else:
                semantic_ignore_valid = semantic_ignore_valid.to(
                    device=y.device, dtype=torch.bool
                )
                if semantic_ignore_valid.ndim == 1:
                    semantic_ignore_valid = semantic_ignore_valid.view(-1, 1, 1, 1)
                elif semantic_ignore_valid.ndim == 2:
                    semantic_ignore_valid = semantic_ignore_valid.view(
                        semantic_ignore_valid.shape[0], 1, 1, 1
                    )
                elif semantic_ignore_valid.ndim == 3:
                    semantic_ignore_valid = semantic_ignore_valid.unsqueeze(1)
                if (
                    semantic_ignore_valid.ndim != 4
                    or semantic_ignore_valid.shape[0] != cell_mask.shape[0]
                    or semantic_ignore_valid.shape[1] != 1
                ):
                    raise ValueError(
                        "semantic_ignore_valid should be broadcastable to [B,1,H,W], "
                        f"got {tuple(semantic_ignore_valid.shape)}"
                    )
            instance_foreground = cell_mask > 0.5
            ignore_mask = (
                semantic_ignore_valid
                & semantic_mask
                & (~instance_foreground)
            )
            bce = F.binary_cross_entropy_with_logits(
                y[:, -1:], cell_mask, reduction="none"
            )
            bce_weight = torch.ones_like(bce)
            bce_weight = torch.where(
                ignore_mask,
                bce_weight.new_full((), self.semantic_ignore_weight),
                bce_weight,
            )
            loss_bce = (bce * bce_weight).sum() / bce_weight.sum().clamp_min(1.0)

        loss = loss_mse + loss_bce

        if self.model.training:
            self._train_flows_loss_sum += loss_mse.item()
            self._train_cellprob_loss_sum += loss_bce.item()
            self._train_loss_count += 1
        else:
            self._val_flows_loss_sum += loss_mse.item()
            self._val_cellprob_loss_sum += loss_bce.item()
            self._val_loss_count += 1

        return loss

    @staticmethod
    def _to_float_tensor(x) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float()
        if isinstance(x, torch.Tensor):
            return x.float()
        raise ValueError(f"不支持的数据类型: {type(x)}")

    @staticmethod
    def _flow_to_rgb(flow: np.ndarray) -> np.ndarray:
        """将流场 [2, H, W] 转为 RGB 圆形色彩图 [H, W, 3] uint8，参考 plot.dx_to_circ"""
        from src.utils.transforms import normalize99
        mag = 255.0 * np.clip(normalize99(np.sqrt(np.sum(flow ** 2, axis=0))), 0, 1.0)
        angles = np.arctan2(flow[1], flow[0]) + np.pi
        mag /= 2.0
        rgb = np.zeros((*flow.shape[1:], 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(mag * (np.cos(angles) + 1), 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip(mag * (np.cos(angles + 2 * np.pi / 3) + 1), 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip(mag * (np.cos(angles + 4 * np.pi / 3) + 1), 0, 255).astype(np.uint8)
        return rgb

    @staticmethod
    def _image_chw_to_rgb_uint8(img_np: np.ndarray) -> np.ndarray:
        """将输入张量 [C, H, W] 转为 [H, W, 3] uint8 RGB：≥3 通道用前三通道；2 通道补第三维；单通道复制为三通道。每通道独立 min-max 到 0–255。"""
        c = img_np.shape[0]
        if c >= 3:
            rgb = img_np[:3].copy()
        elif c == 2:
            rgb = np.concatenate(
                [img_np, np.mean(img_np, axis=0, keepdims=True)], axis=0
            )
        else:
            rgb = np.concatenate([img_np, img_np, img_np], axis=0)
        out = np.zeros((rgb.shape[1], rgb.shape[2], 3), dtype=np.uint8)
        for k in range(3):
            ch = rgb[k]
            mn, mx = float(ch.min()), float(ch.max())
            if mx - mn < 1e-8:
                continue
            out[..., k] = np.clip((ch - mn) / (mx - mn) * 255.0, 0, 255).astype(np.uint8)
        return out

    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """准备Cellpose数据

        Args:
            data: 原始数据字典，包含 'image', 'label', 'label_type' 等

        Returns:
            Dict[str, Any]: 处理后的数据，含 'input' 和 'targets'
        """
        image = self._to_float_tensor(data["image"])
        if image.ndim == 3:
            image = image.unsqueeze(0)

        if (
            self.model is not None
            and self.model.training
            and self._degradation_batch_level
            and self._degradation_cfg.get("enabled", False)
        ):
            deg = self._degradation_cfg
            deg_rng = np.random
            plan = build_pixel_degradation_batch_plan(
                image.shape[0],
                prob=float(deg.get("prob", 0.5)),
                poisson_noise=bool(deg.get("poisson_noise", True)),
                gaussian_blur=bool(deg.get("gaussian_blur", True)),
                downsample=bool(deg.get("downsample", True)),
                aniso_blur=bool(deg.get("aniso_blur", True)),
                rng=deg_rng,
            )
            ims = []
            for b in range(image.shape[0]):
                hwc = (
                    image[b].permute(1, 2, 0).contiguous().numpy().astype(np.float32)
                )
                hwc = random_pixel_degradation(
                    hwc,
                    prob=float(deg.get("prob", 0.5)),
                    poisson_noise=bool(deg.get("poisson_noise", True)),
                    poisson_lam_range=tuple(deg.get("poisson_lam_range", (0.5, 5.0))),
                    gaussian_blur=bool(deg.get("gaussian_blur", True)),
                    gaussian_sigma_range=tuple(
                        deg.get("gaussian_sigma_range", (2.0, 8.0))
                    ),
                    downsample=bool(deg.get("downsample", True)),
                    downsample_factor_range=tuple(
                        deg.get("downsample_factor_range", (2.0, 10.0))
                    ),
                    aniso_blur=bool(deg.get("aniso_blur", True)),
                    aniso_factor_range=tuple(deg.get("aniso_factor_range", (2.0, 12.0))),
                    seed=None,
                    batch_plan=int(plan[b]),
                    rng=deg_rng,
                )
                ims.append(torch.from_numpy(hwc).permute(2, 0, 1).contiguous())
            image = torch.stack(ims, dim=0).float()

        image = image.to(self.device)
        label = self._to_float_tensor(data["label"])

        label_type = data.get("label_type", "mask")
        label_type_str = label_type[0] if isinstance(label_type, (list, tuple)) else label_type

        if label_type_str == "flow_labels":
            mask = label[:, 0:1]
            flow = label[:, 1:3]
        else:
            mask = label
            flow = data.get("flow", None)
            if flow is not None:
                flow = self._to_float_tensor(flow)

        mask = (mask > 0.5).float()
        targets = {
            "mask": mask.to(self.device),
        }
        semantic_mask = data.get("semantic_mask", None)
        if semantic_mask is not None:
            semantic_mask = self._to_float_tensor(semantic_mask)
            if semantic_mask.ndim == 2:
                semantic_mask = semantic_mask.unsqueeze(0).unsqueeze(0)
            elif semantic_mask.ndim == 3:
                if label.ndim == 4 and semantic_mask.shape[0] == label.shape[0]:
                    semantic_mask = semantic_mask.unsqueeze(1)
                else:
                    semantic_mask = semantic_mask.unsqueeze(0)
            if semantic_mask.ndim != 4 or semantic_mask.shape[1] != 1:
                raise ValueError(
                    f"semantic_mask should be [B,1,H,W], got {tuple(semantic_mask.shape)}"
                )
            targets["semantic_mask"] = (semantic_mask > 0.5).float().to(self.device)
            ratio = data.get("ratio", None)
            coverage = data.get("coverage", None)
            if ratio is not None and coverage is not None:
                ratio = self._to_float_tensor(ratio).to(self.device).view(-1)
                coverage = self._to_float_tensor(coverage).to(self.device).view(-1)
                if ratio.shape[0] != semantic_mask.shape[0]:
                    raise ValueError(
                        "ratio batch size does not match semantic_mask: "
                        f"{ratio.shape[0]} vs {semantic_mask.shape[0]}"
                    )
                if coverage.shape[0] != semantic_mask.shape[0]:
                    raise ValueError(
                        "coverage batch size does not match semantic_mask: "
                        f"{coverage.shape[0]} vs {semantic_mask.shape[0]}"
                    )
                semantic_ignore_valid = (
                    torch.isfinite(ratio)
                    & torch.isfinite(coverage)
                    & (ratio >= self.semantic_ignore_ratio_min)
                    & (ratio <= self.semantic_ignore_ratio_max)
                    & (coverage >= self.semantic_ignore_coverage_min)
                )
                targets["semantic_ignore_valid"] = semantic_ignore_valid.to(
                    self.device
                )
        if flow is not None:
            targets["flow"] = flow.to(self.device)
        elif label_type_str == "flow_labels":
            logger.warning("未找到流场数据，Cellpose模型可能无法正常工作")

        return {"input": image, "targets": targets}

    @staticmethod
    def _unwrap_predictions(predictions):
        """Support models that return either y or (y, feature_vec)."""
        if isinstance(predictions, (tuple, list)):
            return predictions[0]
        return predictions

    def compute_loss(
        self, predictions: torch.Tensor, targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """计算Cellpose损失

        Args:
            predictions: 模型预测结果 [B, 3, H, W] (flow_y, flow_x, cell_prob)
            targets: 目标数据字典

        Returns:
            torch.Tensor: 损失值
        """
        predictions = self._unwrap_predictions(predictions)
        mask_target = targets["mask"]
        flow_target = targets.get("flow", None)
        semantic_mask = targets.get("semantic_mask", None)
        semantic_ignore_valid = targets.get("semantic_ignore_valid", None)

        if flow_target is None:
            raise ValueError("Cellpose损失计算需要流场数据，但 targets 中未包含 'flow'")

        lbl = torch.cat([mask_target, flow_target], dim=1)  # [B, 3, H, W]
        loss = self._loss_fn_seg(
            lbl,
            predictions,
            self.device,
            semantic_mask=semantic_mask,
            semantic_ignore_valid=semantic_ignore_valid,
        )
        return loss

    def train_step(self, batch_data: Dict[str, Any]) -> Dict[str, float]:
        """训练步骤。"""
        processed_data = self.prepare_data(batch_data)

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.amp.autocast(
            device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
        ):
            predictions = self.model(processed_data["input"])
            loss = self.compute_loss(predictions, processed_data["targets"])

        return {
            "loss_tensor": loss,
            "predictions": self._unwrap_predictions(predictions),
        }


    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        """后处理预测结果（最小实现，仅返回原始预测值）

        Args:
            predictions: 模型预测结果 [B, 3, H, W]

        Returns:
            Dict[str, Any]: 包含原始预测值的字典
        """
        predictions = self._unwrap_predictions(predictions)
        return {
            "predictions": predictions.detach(),
        }




    def on_epoch_start(self, epoch: int):
        """Epoch开始回调"""
        super().on_epoch_start(epoch)
        self._train_flows_loss_sum = 0.0
        self._train_cellprob_loss_sum = 0.0
        self._train_loss_count = 0
        self._val_flows_loss_sum = 0.0
        self._val_cellprob_loss_sum = 0.0
        self._val_loss_count = 0
        if self.enable_wandb_logging:
            self.epoch_start_time = time.time()

    def _should_run_val_visualization(self) -> bool:
        """是否在本轮验证末尾写入 wandb 图像（与原先 on_epoch_callback 频率一致）。"""
        if not self.vis_enabled:
            return False
        try:
            if self.tracker.run is None:
                return False
        except Exception:
            return False
        epoch = getattr(self, "epoch", 0)
        return (epoch + 1) % self.vis_frequency == 0

    def validate_epoch(
        self, val_loader, split: str = "val"
    ) -> Dict[str, float]:
        """在当前 ``split`` 对应的 DataLoader 上累计验证损失。

        当 ``split=="val"`` 且开启可视化时，用单次遍历中的水库抽样随机保留
        ``vis_max_images`` 张样本做 wandb 拼图（与原先随机索引后再 forward 等价随机性，
        且不额外跑一遍模型）。
        """
        self.model.eval()
        total_loss = 0.0
        num_batches_val = 0

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        do_vis = self._should_run_val_visualization() and split == "val"
        k = max(1, self.vis_max_images)
        reservoir: List[dict] = []
        rng = np.random.default_rng(self.config.get("seed", 0))
        sample_count = 0

        with torch.no_grad():
            for batch in val_loader:
                processed = self.prepare_data(batch)
                inputs = processed["input"]
                targets = processed["targets"]

                with torch.amp.autocast(
                    device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
                ):
                    predictions = self.model(inputs)
                    loss = self.compute_loss(predictions, targets)
                    predictions = self._unwrap_predictions(predictions)

                total_loss += loss.item()
                num_batches_val += 1

                if do_vis and targets.get("flow") is not None:
                    B = inputs.shape[0]
                    for i in range(B):
                        sample_count += 1
                        item = {
                            "img_np": inputs[i].detach().cpu().float().numpy(),
                            "pred_np": predictions[i].detach().cpu().float().numpy(),
                            "gt_flow": targets["flow"][i].detach().cpu().float().numpy(),
                            "gt_mask": targets["mask"][i, 0].detach().cpu().float().numpy(),
                        }
                        if len(reservoir) < k:
                            reservoir.append(item)
                        else:
                            j = int(rng.integers(1, sample_count + 1))
                            if j <= k:
                                reservoir[j - 1] = item

        if do_vis and reservoir:
            step = self.get_global_step()
            try:
                vis_image = self._build_flow_visual_wandb_from_reservoir(reservoir)
                payload = {}
                if vis_image is not None:
                    payload["visual"] = vis_image
                if payload:
                    self.tracker.log(payload, step=step, commit=False)
            except Exception as e:
                logger.warning("验证阶段可视化写入 wandb 失败: %s", e)

        if num_batches_val == 0:
            return {}
        return {"loss": total_loss / num_batches_val}

    def _build_flow_visual_wandb_from_reservoir(self, reservoir: List[dict]):
        """由水库样本拼主流场 + cellprob 长条图。"""
        if not reservoir:
            return None
        images_list = []
        for s in reservoir[: self.vis_max_images]:
            img_np = s["img_np"]
            pred_np = s["pred_np"]
            gt_flow = s["gt_flow"]
            gt_mask = s["gt_mask"]
            input_rgb = self._image_chw_to_rgb_uint8(img_np)
            gt_flow_rgb = self._flow_to_rgb(gt_flow)
            pred_flow_rgb = self._flow_to_rgb(pred_np[:2])
            gt_prob = (np.clip(gt_mask, 0, 1) * 255).astype(np.uint8)
            gt_prob_rgb = np.stack([gt_prob, gt_prob, gt_prob], axis=-1)
            pred_prob = 1.0 / (1.0 + np.exp(-pred_np[2]))
            pred_prob = (np.clip(pred_prob, 0, 1) * 255).astype(np.uint8)
            pred_prob_rgb = np.stack([pred_prob, pred_prob, pred_prob], axis=-1)
            row = np.concatenate(
                [input_rgb, gt_flow_rgb, pred_flow_rgb, gt_prob_rgb, pred_prob_rgb],
                axis=1,
            )
            images_list.append(row)
        grid = np.concatenate(images_list, axis=0)
        caption = "Input | GT Flow | Pred Flow | GT CellProb | Pred CellProb"
        return self.tracker.image(grid, caption=caption)

















    def on_epoch_callback(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        """Epoch回调方法 - 记录loss和可视化到WandB"""
        if not self.enable_wandb_logging or self.tracker.run is None:
            return

        epoch_time = None
        if self.epoch_start_time is not None:
            epoch_time = time.time() - self.epoch_start_time

        current_lr = self.get_current_lr()

        log_data = {
            "epoch": epoch,
            "learning_rate": current_lr,
        }

        if "loss" in train_metrics:
            log_data["train_loss"] = train_metrics["loss"]
            log_data["train_metrics/loss"] = train_metrics["loss"]
        if self._train_loss_count > 0:
            log_data["train_metrics/flows_loss"] = self._train_flows_loss_sum / self._train_loss_count
            log_data["train_metrics/cellprob_loss"] = self._train_cellprob_loss_sum / self._train_loss_count

        if "loss" in val_metrics:
            log_data["val_loss"] = val_metrics["loss"]
            log_data["val_metrics/loss"] = val_metrics["loss"]
        if self._val_loss_count > 0:
            log_data["val_metrics/flows_loss"] = self._val_flows_loss_sum / self._val_loss_count
            log_data["val_metrics/cellprob_loss"] = self._val_cellprob_loss_sum / self._val_loss_count

        if epoch_time is not None:
            log_data["timing/epoch_time"] = epoch_time
            log_data["timing/epoch_time_minutes"] = epoch_time / 60.0

        self.tracker.log(log_data, step=self.get_global_step())
