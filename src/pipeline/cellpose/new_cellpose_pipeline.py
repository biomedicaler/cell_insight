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

from src.models.cellpose import dynamics, utils, plot
from src.utils import net_utils
from src.utils.transforms import (
    build_pixel_degradation_batch_plan,
    random_pixel_degradation,
)
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
from ...evaluation.segmentation_metrics import InstanceSegMetricsTorch
import logging
import wandb
    

logger = logging.getLogger(__name__)


@register_pipeline("w_cellpose")
class CellposePipeline(BasePipeline):
    """Cellpose Pipeline - 需要流场数据"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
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

        # WandB配置
        self.wandb_config = config.get("wandb", {})
        self.enable_wandb_logging = self.wandb_config.get("enabled", True)
        self.wandb_run = None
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
        flow_freq_config = vis_config.get("flow_frequency", {})
        self.flow_frequency_vis_enabled = (
            bool(flow_freq_config.get("enabled", True)) and self.vis_enabled
        )
        self.flow_frequency_vis_max_images = max(
            1,
            int(flow_freq_config.get("max_images", self.vis_max_images)),
        )
        self.flow_frequency_panel_size = max(
            32,
            int(flow_freq_config.get("panel_size", 160)),
        )
        self.flow_frequency_high_freq_cutoff = float(
            flow_freq_config.get("high_freq_cutoff", 0.35)
        )
        self.flow_frequency_use_hann = bool(
            flow_freq_config.get("use_hann_window", True)
        )
        self.flow_frequency_subtract_mean = bool(
            flow_freq_config.get("subtract_mean", True)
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
        from src.models.cellpose.transforms import normalize99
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
            deg_rng = np.random.RandomState()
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
    
    def inference_dataset(self, dataset_name: str, data_loader, output_dir):
        """推理数据集（最小实现，仅记录日志）
        
        Args:
            dataset_name: 数据集名称
            data_loader: 数据加载器
            output_dir: 输出目录
        """
        self.logger.warning(f"推理功能未实现，跳过 {dataset_name} 数据集的推理")

    def _init_wandb(self, mode: str = "train"):
        """初始化 wandb。mode 与 BasePipeline.run_inference 一致：inference 时使用 {project}-inference。"""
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

    def on_training_start(self, config: Dict[str, Any]):
        """训练开始回调"""
        super().on_training_start(config)
        if self.enable_wandb_logging:
            self._init_wandb()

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
            if wandb.run is None:
                return False
        except Exception:
            return False
        epoch = getattr(self, "epoch", 0)
        return (epoch + 1) % self.vis_frequency == 0

    def validate_epoch(
        self, val_loader, use_ema: bool = True, split: str = "val"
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
        k = max(
            1,
            self.vis_max_images,
            self.flow_frequency_vis_max_images if self.flow_frequency_vis_enabled else 0,
        )
        reservoir: List[dict] = []
        rng = np.random.default_rng()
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
                freq_images, freq_metrics = self._build_flow_frequency_wandb_from_reservoir(reservoir)
                payload = {}
                if vis_image is not None:
                    payload["visual"] = vis_image
                for name, freq_image in freq_images.items():
                    payload[f"flow_frequency_reservoir_{name}"] = freq_image
                payload.update(freq_metrics)
                if payload:
                    wandb.log(payload, step=step, commit=False)
            except Exception as e:
                logger.warning("验证阶段可视化写入 wandb 失败: %s", e)

        avg_loss = total_loss / num_batches_val if num_batches_val > 0 else 0.0
        return {"loss": avg_loss}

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
        return wandb.Image(grid, caption=caption)

    @staticmethod
    def _safe_float_array(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _normalize_to_unit(
        x: np.ndarray, vmin: Optional[float] = None, vmax: Optional[float] = None
    ) -> np.ndarray:
        arr = CellposePipeline._safe_float_array(x)
        if vmin is None:
            vmin = float(np.percentile(arr, 1.0))
        if vmax is None:
            vmax = float(np.percentile(arr, 99.0))
        if vmax - vmin < 1e-8:
            return np.zeros_like(arr, dtype=np.float32)
        return np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _to_heatmap_uint8(
        x: np.ndarray, vmin: Optional[float] = None, vmax: Optional[float] = None
    ) -> np.ndarray:
        normed = CellposePipeline._normalize_to_unit(x, vmin=vmin, vmax=vmax)
        anchors = np.array(
            [
                [0, 0, 64],
                [0, 128, 255],
                [0, 255, 128],
                [255, 255, 0],
                [255, 0, 0],
            ],
            dtype=np.float32,
        )
        pos = normed * (len(anchors) - 1)
        lo = np.floor(pos).astype(np.int32)
        hi = np.clip(lo + 1, 0, len(anchors) - 1)
        frac = (pos - lo)[..., None]
        rgb = anchors[lo] * (1.0 - frac) + anchors[hi] * frac
        return np.clip(rgb, 0, 255).astype(np.uint8)

    def _fft_power(self, flow_ch: np.ndarray) -> np.ndarray:
        arr = self._safe_float_array(flow_ch)
        if self.flow_frequency_subtract_mean:
            arr = arr - float(arr.mean())
        if self.flow_frequency_use_hann and arr.ndim == 2:
            wy = np.hanning(arr.shape[0]).astype(np.float32)
            wx = np.hanning(arr.shape[1]).astype(np.float32)
            arr = arr * wy[:, None] * wx[None, :]
        fft = np.fft.fftshift(np.fft.fft2(arr))
        return np.abs(fft).astype(np.float64) ** 2

    def _fft_power_image_triplet(
        self, gt_ch: np.ndarray, pred_ch: np.ndarray, residual_ch: np.ndarray
    ) -> List[np.ndarray]:
        powers = [
            self._fft_power(gt_ch),
            self._fft_power(pred_ch),
            self._fft_power(residual_ch),
        ]
        logs = [np.log1p(power) for power in powers]
        joined = np.concatenate([log.ravel() for log in logs])
        vmin = float(np.percentile(joined, 1.0))
        vmax = float(np.percentile(joined, 99.5))
        return [self._to_heatmap_uint8(log, vmin=vmin, vmax=vmax) for log in logs]

    @staticmethod
    def _hstack_with_separator(panels: List[np.ndarray], sep: int = 2) -> np.ndarray:
        if not panels:
            return np.zeros((1, 1, 3), dtype=np.uint8)
        height = max(panel.shape[0] for panel in panels)
        padded = []
        for panel in panels:
            if panel.shape[0] < height:
                pad = np.zeros((height - panel.shape[0], panel.shape[1], 3), dtype=np.uint8)
                panel = np.concatenate([panel, pad], axis=0)
            padded.append(panel)
        separator = np.full((height, sep, 3), 255, dtype=np.uint8)
        row = padded[0]
        for panel in padded[1:]:
            row = np.concatenate([row, separator, panel], axis=1)
        return row

    @staticmethod
    def _pad_width(image: np.ndarray, width: int) -> np.ndarray:
        if image.shape[1] >= width:
            return image
        pad = np.zeros((image.shape[0], width - image.shape[1], 3), dtype=np.uint8)
        return np.concatenate([image, pad], axis=1)

    @staticmethod
    def _resize_image_uint8(image: np.ndarray, height: int, width: int) -> np.ndarray:
        image = np.asarray(image, dtype=np.uint8)
        try:
            import cv2

            return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        except Exception:
            y_idx = np.linspace(0, image.shape[0] - 1, height).round().astype(np.int32)
            x_idx = np.linspace(0, image.shape[1] - 1, width).round().astype(np.int32)
            return image[y_idx][:, x_idx]

    @staticmethod
    def _with_title(image: np.ndarray, title: str) -> np.ndarray:
        image = np.asarray(image, dtype=np.uint8)
        title_h = 20
        bar = np.full((title_h, image.shape[1], 3), 245, dtype=np.uint8)
        try:
            import cv2

            cv2.putText(
                bar,
                title[:40],
                (4, 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
        except Exception:
            pass
        return np.concatenate([bar, image], axis=0)

    @staticmethod
    def _vstack_with_separator(rows: List[np.ndarray], sep: int = 4) -> np.ndarray:
        if not rows:
            return np.zeros((1, 1, 3), dtype=np.uint8)
        width = max(row.shape[1] for row in rows)
        padded = [CellposePipeline._pad_width(row, width) for row in rows]
        separator = np.full((sep, width, 3), 255, dtype=np.uint8)
        grid = padded[0]
        for row in padded[1:]:
            grid = np.concatenate([grid, separator, row], axis=0)
        return grid

    @staticmethod
    def _radial_power_spectrum(power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        power = np.asarray(power, dtype=np.float64)
        h, w = power.shape
        yy, xx = np.indices((h, w))
        cy = (h - 1) / 2.0
        cx = (w - 1) / 2.0
        radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        max_radius = max(float(radius.max()), 1e-8)
        radius_norm = radius / max_radius
        n_bins = max(16, min(128, int(max(h, w) // 2)))
        bin_idx = np.minimum((radius_norm * n_bins).astype(np.int32), n_bins - 1)
        sums = np.bincount(bin_idx.ravel(), weights=power.ravel(), minlength=n_bins)
        counts = np.bincount(bin_idx.ravel(), minlength=n_bins).clip(min=1)
        centers = (np.arange(n_bins, dtype=np.float32) + 0.5) / n_bins
        return centers, sums / counts

    @staticmethod
    def _render_radial_spectrum_plot(
        spectra: List[np.ndarray],
        height: int,
        width: int,
        title: str,
        labels: Optional[List[str]] = None,
    ) -> np.ndarray:
        image = np.full((height, width, 3), 255, dtype=np.uint8)
        if not spectra:
            return image

        logs = [np.log1p(CellposePipeline._safe_float_array(s)) for s in spectra]
        if labels is None:
            labels = [f"curve_{i}" for i in range(len(logs))]

        try:
            import os

            os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
            os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure

            dpi = 100
            fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            for log_spectrum, label in zip(logs, labels):
                x = np.linspace(0.0, 1.0, len(log_spectrum), dtype=np.float32)
                ax.plot(x, log_spectrum, linewidth=1.4, label=label)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("normalized radial frequency", fontsize=8)
            ax.set_ylabel("log1p(mean power)", fontsize=8)
            ax.grid(True, alpha=0.25, linewidth=0.6)
            ax.legend(loc="upper right", fontsize=7, framealpha=0.85)
            ax.tick_params(axis="both", labelsize=7)
            fig.tight_layout(pad=0.7)
            canvas.draw()
            rgba = np.asarray(canvas.buffer_rgba())
            return rgba[..., :3].copy()
        except Exception:
            logger.debug("matplotlib radial spectrum rendering failed", exc_info=True)

        colors = [
            np.array([31, 119, 180], dtype=np.uint8),
            np.array([214, 39, 40], dtype=np.uint8),
            np.array([44, 160, 44], dtype=np.uint8),
        ]
        joined = np.concatenate([log.ravel() for log in logs])
        vmin = float(np.percentile(joined, 1.0))
        vmax = float(np.percentile(joined, 99.0))
        if vmax - vmin < 1e-8:
            return image

        left = 6
        right = max(left + 1, width - 4)
        top = 4
        bottom = max(top + 1, height - 6)
        image[bottom : bottom + 1, left:right] = 0
        image[top:bottom, left : left + 1] = 0

        for curve_idx, log_spectrum in enumerate(logs):
            normed = np.clip((log_spectrum - vmin) / (vmax - vmin), 0.0, 1.0)
            xs = np.linspace(left, right - 1, len(normed))
            ys = bottom - normed * (bottom - top)
            color = colors[curve_idx % len(colors)]
            for i in range(len(xs) - 1):
                n = int(max(abs(xs[i + 1] - xs[i]), abs(ys[i + 1] - ys[i]))) + 1
                line_x = np.linspace(xs[i], xs[i + 1], n).round().astype(np.int32)
                line_y = np.linspace(ys[i], ys[i + 1], n).round().astype(np.int32)
                valid = (
                    (line_x >= 0)
                    & (line_x < width)
                    & (line_y >= 0)
                    & (line_y < height)
                )
                image[line_y[valid], line_x[valid]] = color

        legend_y = 4
        for idx, color in enumerate(colors[: len(spectra)]):
            x0 = width - 36
            y0 = legend_y + idx * 8
            image[y0 : y0 + 4, x0 : x0 + 24] = color
        return image

    def _high_freq_ratio(self, power: np.ndarray) -> float:
        power = np.asarray(power, dtype=np.float64)
        h, w = power.shape
        yy, xx = np.indices((h, w))
        cy = (h - 1) / 2.0
        cx = (w - 1) / 2.0
        radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        radius_norm = radius / max(float(radius.max()), 1e-8)
        total = float(power.sum())
        if total <= 1e-12:
            return 0.0
        cutoff = float(np.clip(self.flow_frequency_high_freq_cutoff, 0.0, 1.0))
        return float(power[radius_norm > cutoff].sum() / total)

    @staticmethod
    def _flow_gradient_magnitude(flow: np.ndarray) -> np.ndarray:
        flow = CellposePipeline._safe_float_array(flow)
        if flow.shape[-2] < 2 or flow.shape[-1] < 2:
            return np.zeros(flow.shape[-2:], dtype=np.float32)
        fy = flow[0]
        fx = flow[1]
        dfy_dy, dfy_dx = np.gradient(fy)
        dfx_dy, dfx_dx = np.gradient(fx)
        grad = np.sqrt(dfy_dy ** 2 + dfy_dx ** 2 + dfx_dy ** 2 + dfx_dx ** 2)
        return grad.astype(np.float32)

    def _flow_frequency_metrics_for_sample(
        self, gt_flow: np.ndarray, pred_flow: np.ndarray
    ) -> Dict[str, float]:
        metrics = {}
        residual = pred_flow - gt_flow
        for axis_name, axis_idx in (("y", 0), ("x", 1)):
            ratios = {}
            for name, flow in (
                ("gt", gt_flow),
                ("pred", pred_flow),
                ("residual", residual),
            ):
                ratio = self._high_freq_ratio(self._fft_power(flow[axis_idx]))
                ratios[name] = ratio
                metrics[f"high_freq_ratio_{name}_{axis_name}"] = ratio
            metrics[f"high_freq_ratio_delta_pred_minus_gt_{axis_name}"] = (
                ratios["pred"] - ratios["gt"]
            )
        return metrics

    def _build_flow_frequency_wandb_from_reservoir(
        self, reservoir: List[dict]
    ) -> tuple[Dict[str, wandb.Image], Dict[str, float]]:
        if not self.flow_frequency_vis_enabled or not reservoir:
            return {}, {}

        fft_rows = []
        gradient_rows = []
        radial_spectra: Dict[str, Dict[str, List[np.ndarray]]] = {
            "y": {"gt": [], "pred": [], "residual": []},
            "x": {"gt": [], "pred": [], "residual": []},
        }
        metric_values: Dict[str, List[float]] = {}
        samples = reservoir[: self.flow_frequency_vis_max_images]
        panel_size = self.flow_frequency_panel_size
        for sample_idx, sample in enumerate(samples):
            gt_flow = 5.0 * self._safe_float_array(sample["gt_flow"][:2])
            pred_flow = self._safe_float_array(sample["pred_np"][:2])
            residual = pred_flow - gt_flow

            for key, value in self._flow_frequency_metrics_for_sample(gt_flow, pred_flow).items():
                metric_values.setdefault(key, []).append(value)

            row_fft_panels = []
            for axis_name, axis_idx in (("y", 0), ("x", 1)):
                axis_fft_panels = self._fft_power_image_triplet(
                    gt_flow[axis_idx],
                    pred_flow[axis_idx],
                    residual[axis_idx],
                )
                labels = (
                    f"s{sample_idx} gt_{axis_name}",
                    f"s{sample_idx} pred_{axis_name}",
                    f"s{sample_idx} residual_{axis_name}",
                )
                row_fft_panels.extend(
                    [
                        self._with_title(
                            self._resize_image_uint8(panel, panel_size, panel_size),
                            label,
                        )
                        for panel, label in zip(axis_fft_panels, labels)
                    ]
                )

                for name, flow in (
                    ("gt", gt_flow),
                    ("pred", pred_flow),
                    ("residual", residual),
                ):
                    power = self._fft_power(flow[axis_idx])
                    radial_spectra[axis_name][name].append(
                        self._radial_power_spectrum(power)[1]
                    )
            fft_rows.append(self._hstack_with_separator(row_fft_panels))

            gt_grad = self._flow_gradient_magnitude(gt_flow)
            pred_grad = self._flow_gradient_magnitude(pred_flow)
            residual_grad = self._flow_gradient_magnitude(residual)
            grad_error = np.abs(pred_grad - gt_grad)
            grad_joined = np.concatenate(
                [
                    gt_grad.ravel(),
                    pred_grad.ravel(),
                    grad_error.ravel(),
                    residual_grad.ravel(),
                ]
            )
            grad_vmin = float(np.percentile(grad_joined, 1.0))
            grad_vmax = float(np.percentile(grad_joined, 99.0))
            gradient_panels = (
                ("gt_grad", gt_grad),
                ("pred_grad", pred_grad),
                ("abs_grad_error", grad_error),
                ("residual_grad", residual_grad),
            )
            gradient_rows.append(
                self._hstack_with_separator(
                    [
                        self._with_title(
                            self._resize_image_uint8(
                                self._to_heatmap_uint8(
                                    panel,
                                    vmin=grad_vmin,
                                    vmax=grad_vmax,
                                ),
                                panel_size,
                                panel_size,
                            ),
                            f"s{sample_idx} {label}",
                        )
                        for label, panel in gradient_panels
                    ]
                )
            )

        if not fft_rows and not gradient_rows:
            return {}, {}

        radial_panels = []
        for axis_name in ("y", "x"):
            mean_spectra = []
            for name in ("gt", "pred", "residual"):
                spectra = radial_spectra[axis_name][name]
                if spectra:
                    mean_spectra.append(np.mean(np.stack(spectra, axis=0), axis=0))
            if mean_spectra:
                radial_plot = self._render_radial_spectrum_plot(
                    mean_spectra,
                    height=max(panel_size, 220),
                    width=max(panel_size * 3, 520),
                    title=f"Reservoir Mean Radial Power Spectrum - flow_{axis_name}",
                    labels=["GT mean", "Pred mean", "Residual mean"],
                )
                radial_panels.append(radial_plot)

        images = {}
        if fft_rows:
            fft_grid = self._vstack_with_separator(fft_rows)
            images["fft"] = wandb.Image(
                fft_grid,
                caption=(
                    "Rows are reservoir samples. Columns: "
                    "gt_y, pred_y, residual_y, gt_x, pred_x, residual_x. "
                    "Residual = Pred - GT. GT flow scaled by 5.0."
                ),
            )
        if radial_panels:
            radial_grid = self._hstack_with_separator(radial_panels, sep=8)
            images["radial"] = wandb.Image(
                radial_grid,
                caption=(
                    "Reservoir mean radial power spectra. Blue=GT, red=Pred, "
                    "green=Residual. Residual = Pred - GT."
                ),
            )
        if gradient_rows:
            gradient_grid = self._vstack_with_separator(gradient_rows)
            images["gradient"] = wandb.Image(
                gradient_grid,
                caption=(
                    "Rows are reservoir samples. Columns: GT |grad flow|, "
                    "Pred |grad flow|, abs gradient error, |grad residual flow|. "
                    "Gradient is computed on the combined 2D flow field."
                ),
            )

        metrics = {
            f"flow_frequency_reservoir/{key}": float(np.mean(values))
            for key, values in metric_values.items()
            if values
        }
        metrics["flow_frequency_reservoir/samples"] = float(len(samples))
        metrics["flow_frequency_reservoir/high_freq_cutoff"] = float(
            np.clip(self.flow_frequency_high_freq_cutoff, 0.0, 1.0)
        )

        return images, metrics

    def on_epoch_callback(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        """Epoch回调方法 - 记录loss和可视化到WandB"""
        if not self.enable_wandb_logging or self.wandb_run is None:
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

        wandb.log(log_data, step=self.get_global_step())

    def on_training_completion(self, final_results: Dict[str, Any]):
        """训练完成回调"""
        super().on_training_completion(final_results)
        if self.enable_wandb_logging and self.wandb_run is not None:
            try:
                wandb.finish()
                logger.info("✅ wandb会话已关闭")
            except Exception as e:
                logger.warning(f"关闭wandb会话失败: {e}")
            finally:
                self.wandb_run = None
