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

        transform_cfg = config.get("transform", {})
        self._degradation_cfg = transform_cfg.get("degradation", {})
        self._degradation_batch_level = bool(self._degradation_cfg.get("batch_level", False))

        # 散度正则配置
        div_cfg = pipeline_config.get("div_reg", {})
        self._div_lambda = float(div_cfg.get("lambda", 0.1))
        self._div_eps = float(div_cfg.get("eps", 0.15))

        # 中心差分卷积核 (f(x+1)-f(x-1))/2，注册为不可训练 buffer
        self._kernel_dy = nn.Parameter(
            torch.tensor([[-0.5], [0.0], [0.5]], dtype=torch.float32).reshape(1, 1, 3, 1),
            requires_grad=False,
        )
        self._kernel_dx = nn.Parameter(
            torch.tensor([[-0.5, 0.0, 0.5]], dtype=torch.float32).reshape(1, 1, 1, 3),
            requires_grad=False,
        )

        self._train_flows_loss_sum = 0.0
        self._train_cellprob_loss_sum = 0.0
        self._train_div_loss_sum = 0.0
        self._train_loss_count = 0
        self._val_flows_loss_sum = 0.0
        self._val_cellprob_loss_sum = 0.0
        self._val_div_loss_sum = 0.0
        self._val_loss_count = 0

    def _compute_divergence(self, flows: torch.Tensor) -> torch.Tensor:
        """对 flow 场计算散度，裁掉最外圈 1 像素避免 padding 伪响应。

        Args:
            flows: [B, 2, H, W]，通道顺序 (flow_y, flow_x)

        Returns:
            [B, 1, H-2, W-2] 散度图
        """
        vy = flows[:, 0:1]  # [B, 1, H, W]
        vx = flows[:, 1:2]  # [B, 1, H, W]
        k_dy = self._kernel_dy.to(flows.device, dtype=flows.dtype)
        k_dx = self._kernel_dx.to(flows.device, dtype=flows.dtype)
        dvy_dy = F.conv2d(vy, k_dy, padding=(1, 0))  # [B, 1, H, W]
        dvx_dx = F.conv2d(vx, k_dx, padding=(0, 1))  # [B, 1, H, W]
        div = dvy_dy + dvx_dx                         # [B, 1, H, W]
        return div[:, :, 1:-1, 1:-1]                   # [B, 1, H-2, W-2]

    def _divergence_loss(
        self,
        pred_flows: torch.Tensor,
        gt_flows: torch.Tensor,
    ) -> torch.Tensor:
        """散度区域对齐损失（单边 hinge + ignore band）。

        将像素分为三个区域：
        - core:   div_gt > tau 的原始正区域，惩罚 pred_div < tau
        - ignore: core 膨胀后的边界缓冲带，不参与 loss
        - neg:    ignore 之外的远负区域，惩罚 pred_div > tau

        Args:
            pred_flows: 模型预测 flow [B, 2, H, W]（已在 5× 尺度）
            gt_flows:   GT flow [B, 2, H, W]（已在 5× 尺度）

        Returns:
            标量 loss
        """
        tau = self._div_eps

        with torch.no_grad():
            div_gt = self._compute_divergence(gt_flows)
            core = (div_gt > tau).float()                     # [B, 1, H-2, W-2]
            dilated = F.max_pool2d(core, kernel_size=3, stride=1, padding=1)
            dilated = (dilated > 0.5).float()
            neg = 1.0 - dilated                               # ignore = dilated - core

        div_pred = self._compute_divergence(pred_flows)

        neg_violation = neg * (div_pred > tau).float()

        loss_pos = (core * F.relu(tau - div_pred)).sum() / (core.sum() + 1e-6)
        loss_neg = (neg * F.relu(div_pred - tau)).sum() / (neg_violation.sum() + 1e-6)

        return loss_pos + loss_neg

    def _loss_fn_seg(
        self, lbl: torch.Tensor, y: torch.Tensor, device: torch.device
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
        criterion2 = nn.BCEWithLogitsLoss(reduction="mean")
        
        veci = 5.0 * lbl[:, -2:]  
        pred_flows = y[:, -3:-1]
        loss_mse = criterion(pred_flows, veci)  
        loss_mse /= 2.0
        
        loss_bce = criterion2(y[:, -1], (lbl[:, -3] > 0.5).to(y.dtype))

        # loss_div = self._divergence_loss(pred_flows, veci)
        loss_div = torch.tensor(0.0)

        loss = loss_mse + loss_bce + self._div_lambda * loss_div
        # logger.info("loss_mse: %.4f, loss_bce: %.4f, loss_div: %.4f", loss_mse.item(), loss_bce.item(), loss_div.item())

        if self.model.training:
            self._train_flows_loss_sum += loss_mse.item()
            self._train_cellprob_loss_sum += loss_bce.item()
            self._train_div_loss_sum += loss_div.item()
            self._train_loss_count += 1
        else:
            self._val_flows_loss_sum += loss_mse.item()
            self._val_cellprob_loss_sum += loss_bce.item()
            self._val_div_loss_sum += loss_div.item()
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
        targets = {"mask": mask.to(self.device)}
        if flow is not None:
            targets["flow"] = flow.to(self.device)
        elif label_type_str == "flow_labels":
            logger.warning("未找到流场数据，Cellpose模型可能无法正常工作")

        return {"input": image, "targets": targets}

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
        mask_target = targets["mask"]
        flow_target = targets.get("flow", None)

        if flow_target is None:
            raise ValueError("Cellpose损失计算需要流场数据，但 targets 中未包含 'flow'")

        lbl = torch.cat([mask_target, flow_target], dim=1)  # [B, 3, H, W]
        return self._loss_fn_seg(lbl, predictions, self.device)

    
    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        """后处理预测结果（最小实现，仅返回原始预测值）
        
        Args:
            predictions: 模型预测结果 [B, 3, H, W]
            
        Returns:
            Dict[str, Any]: 包含原始预测值的字典
        """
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
        self.logger.info(f"推理功能未实现，跳过 {dataset_name} 数据集的推理")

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
        self._train_div_loss_sum = 0.0
        self._train_loss_count = 0
        self._val_flows_loss_sum = 0.0
        self._val_cellprob_loss_sum = 0.0
        self._val_div_loss_sum = 0.0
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
        ema_applied = False
        if use_ema and self.ema is not None:
            self.ema.apply_shadow()
            ema_applied = True

        self.model.eval()
        total_loss = 0.0
        num_batches_val = 0

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        do_vis = self._should_run_val_visualization() and split == "val"
        k = max(1, self.vis_max_images)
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

        if ema_applied:
            self.ema.restore()

        if do_vis and reservoir:
            step = self.get_global_step()
            try:
                vis_image = self._build_flow_visual_wandb_from_reservoir(reservoir)
                div_image = self._build_div_visual_wandb_from_reservoir(reservoir)
                payload = {}
                if vis_image is not None:
                    payload[f"visual/step_{step}"] = vis_image
                if div_image is not None:
                    payload[f"div_visual/step_{step}"] = div_image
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
        for s in reservoir:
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

    def _build_div_visual_wandb_from_reservoir(self, reservoir: List[dict]):
        """与主流场使用同一批水库样本，避免第二次 forward。"""
        if not reservoir:
            return None
        device = self.device
        gt_stack = torch.stack(
            [torch.from_numpy(s["gt_flow"]).float() for s in reservoir]
        ).to(device)
        pred_stack = torch.stack(
            [torch.from_numpy(s["pred_np"][:2]).float() for s in reservoir]
        ).to(device)
        gt_flows_5x = 5.0 * gt_stack
        pred_flows = pred_stack
        div_gt_all = self._compute_divergence(gt_flows_5x)
        div_pred_all = self._compute_divergence(pred_flows)
        mask_f = (div_gt_all > self._div_eps).float()
        mask_f = F.max_pool2d(mask_f, kernel_size=3, stride=1, padding=1)
        mask_bool = mask_f > 0.5
        n = len(reservoir)
        rows = []
        for i in range(n):
            dg = div_gt_all[i, 0].cpu().numpy()
            dp = div_pred_all[i, 0].cpu().numpy()
            m = mask_bool[i, 0].cpu().numpy().astype(np.uint8) * 255
            gt_heat = self._div_to_heatmap(dg)
            pred_heat = self._div_to_heatmap(dp)
            mask_rgb = np.stack([m, m, m], axis=-1)
            rows.append(np.concatenate([gt_heat, pred_heat, mask_rgb], axis=1))
        grid = np.concatenate(rows, axis=0)
        caption = "GT Div | Pred Div | Mask (dilated)"
        return wandb.Image(grid, caption=caption)

    @staticmethod
    def _div_to_heatmap(div: np.ndarray) -> np.ndarray:
        """将单通道散度图 [H, W] 映射为 RGB 热力图 [H, W, 3] uint8。
        蓝→白→红 对应 负→零→正。"""
        vmax = max(abs(div.min()), abs(div.max()), 1e-6)
        normed = np.clip(div / vmax, -1.0, 1.0)  # [-1, 1]
        r = np.clip((normed * 127.5 + 127.5), 0, 255).astype(np.uint8)
        b = np.clip((-normed * 127.5 + 127.5), 0, 255).astype(np.uint8)
        g = np.clip(255 - np.abs(normed) * 255, 0, 255).astype(np.uint8)
        return np.stack([r, g, b], axis=-1)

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
            log_data["train_metrics/div_loss"] = self._train_div_loss_sum / self._train_loss_count

        if "loss" in val_metrics:
            log_data["val_loss"] = val_metrics["loss"]
            log_data["val_metrics/loss"] = val_metrics["loss"]
        if self._val_loss_count > 0:
            log_data["val_metrics/flows_loss"] = self._val_flows_loss_sum / self._val_loss_count
            log_data["val_metrics/cellprob_loss"] = self._val_cellprob_loss_sum / self._val_loss_count
            log_data["val_metrics/div_loss"] = self._val_div_loss_sum / self._val_loss_count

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
