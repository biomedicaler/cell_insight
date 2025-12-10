"""
Cellpose Pipeline
专门处理Cellpose模型的Pipeline实现
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional
from tqdm import trange
import time

from src.models.cellpose import dynamics, utils, plot
from src.utils import net_utils
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
from ...evaluation.segmentation_metrics import InstanceSegMetricsTorch
import logging

logger = logging.getLogger(__name__)


@register_pipeline("cellpose")
class CellposePipeline(BasePipeline):
    """Cellpose Pipeline - 需要流场数据"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.diameter = config.get("diameter", 30.0)
        self.flow_threshold = config.get("flow_threshold", 0.4)
        self.cellprob_threshold = config.get("cellprob_threshold", 0.0)
        self.normalize = config.get("normalize", True)
        self.min_size = config.get("min_size", 15)
        self.max_size_fraction = config.get("max_size_fraction", 0.4)
        self.niter = config.get("niter", 200)
        self.stitch_threshold = config.get("stitch_threshold", 0.0)
        self.do_3D = config.get("do_3D", False)

    def _loss_fn_seg(
        self, lbl: torch.Tensor, y: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """
        Calculates the loss function between true labels lbl and prediction y.

        Args:
            lbl (torch.Tensor): True labels (cellprob, flowsY, flowsX).
            y (torch.Tensor): Predicted values (flowsY, flowsX, cellprob).
            device (torch.device): Device on which the tensors are located.

        Returns:
            torch.Tensor: Loss value.
        """
        criterion = nn.MSELoss(reduction="mean")
        criterion2 = nn.BCEWithLogitsLoss(reduction="mean")
        veci = 5.0 * lbl[:, -2:]
        loss = criterion(y[:, -3:-1], veci)
        loss /= 2.0
        loss2 = criterion2(y[:, -1], (lbl[:, -3] > 0.5).to(y.dtype))
        loss = loss + loss2
        return loss

    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """准备Cellpose数据

        Args:
            data: 原始数据字典，包含 'image', 'mask', 'flow' 等

        Returns:
            Dict[str, Any]: 处理后的数据
        """
        # 从DataManager获取的数据格式
        image = data["image"]  # [B, C, H, W]
        label = data["label"]  # [B, C, H, W] - 可能是mask或flow_labels
        label_type = data.get("label_type", "mask")

        # 根据标签类型处理数据
        # label_type 是批次中的列表，取第一个元素判断类型
        label_type_str = (
            label_type[0] if isinstance(label_type, (list, tuple)) else label_type
        )
        if label_type_str == "flow_labels":
            # flow_labels格式: [cell_prob, flow_y, flow_x]
            mask = label[:, 0:1]  # [B, 1, H, W] - 细胞概率
            flow = label[:, 1:3]  # [B, 2, H, W] - 流场数据
        else:  # mask
            mask = label  # [B, 1, H, W] - 传统掩码
            flow = data.get("flow", None)  # [B, 2, H, W] - 预生成的流场数据

        # 检查数据格式
        if isinstance(image, torch.Tensor):
            # 数据已经是tensor格式，直接使用
            # 确保数据类型正确
            image = image.float()
            mask = mask.float()
            if flow is not None:
                flow = flow.float()
        elif isinstance(image, np.ndarray):
            # 数据是numpy格式，转换为tensor
            image = torch.from_numpy(image).float()
            mask = torch.from_numpy(mask).float()
            if flow is not None and isinstance(flow, np.ndarray):
                flow = torch.from_numpy(flow).float()
        else:
            raise ValueError(f"不支持的数据类型: {type(image)}")

        # 确保数据在正确的设备上
        image = image.to(self.device)
        mask = mask.to(self.device)
        if flow is not None:
            flow = flow.to(self.device)

        # Cellpose特定的预处理
        if self.normalize:
            # 使用Cellpose的标准化方法
            image = self._normalize_image(image)

        # 准备目标数据
        targets = {"mask": mask}

        # 添加预生成的流场数据
        if flow is not None:
            targets["flow"] = flow
            logger.debug(f"流场数据形状: {flow.shape}")
        elif label_type_str == "flow_labels":
            logger.warning("未找到流场数据，Cellpose模型可能无法正常工作")

        return {"input": image, "targets": targets}

    def _compute_masks(self, shape, dP, cellprob, flow_threshold=0.4, cellprob_threshold=0.0,
                       min_size=15, max_size_fraction=0.4, niter=None,
                       do_3D=False, stitch_threshold=0.0):
        """ compute masks from flows and cell probability
        dP:[2,Lz,Ly,Lx]
        cellprob:[Lz,Ly,Lx]
        """
        changed_device_from = None
        
        # B,H,W,C 检查输入的shape
        Lz, Ly, Lx = shape[:3]
        tic = time.time()
        if do_3D:
            masks = dynamics.resize_and_compute_masks(
                dP, cellprob, niter=niter, cellprob_threshold=cellprob_threshold,
                flow_threshold=flow_threshold, do_3D=do_3D,
                min_size=min_size, max_size_fraction=max_size_fraction, 
                resize=shape[:3] if (np.array(dP.shape[-3:])!=np.array(shape[:3])).sum() 
                        else None,
                device=self.device)
        else:
            nimg = shape[0]
            Ly0, Lx0 = cellprob[0].shape 
            resize = None if Ly0==Ly and Lx0==Lx else [Ly, Lx]
            tqdm_out = utils.TqdmToLogger(logger, level=logging.INFO)
            iterator = trange(nimg, file=tqdm_out,
                            mininterval=30) if nimg > 1 else range(nimg)
            for i in iterator:
                # turn off min_size for 3D stitching
                min_size0 = min_size if stitch_threshold == 0 or nimg == 1 else -1
                outputs = dynamics.resize_and_compute_masks(
                    dP[:, i], cellprob[i],
                    niter=niter, cellprob_threshold=cellprob_threshold,
                    flow_threshold=flow_threshold, resize=resize,
                    min_size=min_size0, max_size_fraction=max_size_fraction,
                    device=self.device)
                if i==0:
                    masks = np.zeros((nimg, shape[1], shape[2]), outputs.dtype)
                masks[i] = outputs

            if stitch_threshold > 0 and nimg > 1:
                logger.info(
                    f"stitching {nimg} planes using stitch_threshold={stitch_threshold:0.3f} to make 3D masks"
                )
                masks = utils.stitch3D(masks, stitch_threshold=stitch_threshold)
                masks = utils.fill_holes_and_remove_small_masks(
                    masks, min_size=min_size)
            elif nimg > 1:
                logger.warning(
                    "3D stack used, but stitch_threshold=0 and do_3D=False, so masks are made per plane only"
                )

        flow_time = time.time() - tic
        if shape[0] > 1:
            logger.info("masks created in %2.2fs" % (flow_time))
        
        return masks

    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        
        return image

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

        if flow_target is not None:
            # 准备标签数据 (cellprob, flowsY, flowsX)
            # 注意：Cellpose的标签格式是 [cellprob, flowsY, flowsX]
            lbl = torch.cat(
                [
                    mask_target,  # cellprob
                    flow_target[:, 0:1],  # flowsY
                    flow_target[:, 1:2],  # flowsX
                ],
                dim=1,
            )  # [B, 3, H, W]

            # 使用Cellpose的原始损失函数
            loss = self._loss_fn_seg(lbl, predictions, self.device)
        else:
            # 如果没有流场数据，只计算细胞概率损失
            criterion = nn.BCEWithLogitsLoss(reduction="mean")
            loss = criterion(predictions[:, -1:], mask_target)

        return loss

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        """后处理Cellpose预测结果

        Args:
            predictions: 模型预测结果 [B, 3, H, W], tensor

        Returns:
            Dict[str, Any]: 后处理后的结果
        """
        # 分离预测结果
        predictions = predictions.detach().cpu().to(torch.float32).numpy()
        cell_prob = predictions[:, 2:3].squeeze(axis=1)
        dP = predictions[:, 0:2].transpose((1, 0, 2, 3))
        flow_y = predictions[:, 0:1].squeeze(axis=1)
        flow_x = predictions[:, 1:2].squeeze(axis=1)

        # 二值化细胞概率
        binary_mask = (cell_prob > self.cellprob_threshold).astype(float)
        masks = self._compute_masks(cell_prob.shape, dP, cell_prob, flow_threshold=self.flow_threshold,
                        cellprob_threshold=self.cellprob_threshold, min_size=self.min_size,
                    max_size_fraction=self.max_size_fraction, niter=self.niter,
                    stitch_threshold=self.stitch_threshold, do_3D=self.do_3D)
        results = {
            "cell_probability": cell_prob,
            "binary_mask": binary_mask,
            "flow_y": flow_y,
            "flow_x": flow_x,
            "cellprob_threshold": self.cellprob_threshold,
            "flow_threshold": self.flow_threshold,
            "pred_masks": masks,
            # "pred_masks": [masks, [plot.dx_to_circ(dP), dP, cell_prob]],     # masks [B,H,W], dP [2,B,H,W], cell_prob [B,H,W], plot.dx_to_circ(dP) [B, H, W, 3]
        }
        # logger.info(f"mask有{np.max(masks)}个ROI")
        return results

    def inference_dataset(self, dataset_name: str, data_loader, output_dir):
        """对指定数据集进行推理（Cellpose特定实现）

        Args:
            dataset_name: 数据集名称 ("train", "val", "test")
            data_loader: 数据加载器
            output_dir: 输出目录
        """
        self.model.eval()
        self.logger.info(f"开始推理 {dataset_name} 数据集...")

        # 临时设置 target_size=None，使数据集跳过 crop，保持大图用于 tiled 推理
        # 保存原始 transform_config 以便恢复
        original_target_size = None
        dataset = data_loader.dataset
        if isinstance(dataset, torch.utils.data.ConcatDataset):
            # 如果是 ConcatDataset，修改所有子数据集
            for ds in dataset.datasets:
                if hasattr(ds, 'transform_config'):
                    if original_target_size is None:
                        original_target_size = ds.transform_config.get("target_size")
                    ds.transform_config["target_size"] = None
        elif hasattr(dataset, 'transform_config'):
            original_target_size = dataset.transform_config.get("target_size")
            dataset.transform_config["target_size"] = None

        try:
            with torch.no_grad():
                for batch_idx, batch in enumerate(data_loader):
                    # 准备数据（此时图像已归一化但未 crop，保持原始尺寸）
                    processed_data = self.prepare_data(batch)
                    inputs = processed_data["input"]  # [B, C, H, W] tensor
                    
                    # 转换格式：run_net_tiled 期望 [Lz x nchan x Ly x Lx] numpy 格式
                    # [B, C, H, W] tensor -> [B, C, H, W] numpy
                    inputs_np = inputs.cpu().numpy()  # [B, C, H, W]

                    # 模型大图推理（先归一化大图，然后在 run_net_tiled 内部切片）
                    # run_net_tiled 内部会将 [B, C, H, W] 视为 [Lz x nchan x Ly x Lx]
                    predictions = net_utils.run_net_tiled(
                        self.model,
                        inputs_np,
                        batch_size=data_loader.batch_size,
                        augment=False,  # 可以设置为 True 启用 TTA
                        tile_overlap=0.1,
                        bsize=256,
                    )

                    # 保存结果
                    self.save_inference_results(batch, predictions, output_dir, batch_idx)

        finally:
            # 恢复原始的 target_size，不影响训练
            if original_target_size is not None:
                if isinstance(dataset, torch.utils.data.ConcatDataset):
                    for ds in dataset.datasets:
                        if hasattr(ds, 'transform_config'):
                            ds.transform_config["target_size"] = original_target_size
                elif hasattr(dataset, 'transform_config'):
                    dataset.transform_config["target_size"] = original_target_size

        self.logger.info(f"{dataset_name} 数据集推理完成")

    def save_inference_results(
        self,
        batch: Dict[str, Any],
        predictions: Dict[str, Any],
        output_dir,
        batch_idx: int,
    ):
        """保存推理结果（Cellprob特定实现）- 只保存mask

        Args:
            batch: 原始批次数据
            predictions: 模型预测结果[B,H,W,C], ndarray
            output_dir: 输出目录
            batch_idx: 批次索引
        """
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

        cell_prob = predictions[:, :, :, 2:3].squeeze(axis=3)
        dP = predictions[:, :, :, 0:2].transpose((3, 0, 1, 2))
        masks = self._compute_masks(cell_prob.shape, dP, cell_prob, flow_threshold=self.flow_threshold,
                        cellprob_threshold=self.cellprob_threshold, min_size=self.min_size,
                    max_size_fraction=self.max_size_fraction, niter=self.niter,
                    stitch_threshold=self.stitch_threshold, do_3D=self.do_3D)

        # 只保存masks
        for i, image_path in enumerate(image_paths):
            # 获取原图文件名（不含扩展名）
            original_name = Path(image_path).stem
            
            # masks->[BHW], mask_array->[HW]
            if isinstance(masks, torch.Tensor):
                mask_array = masks[i].cpu().numpy()
            else:
                mask_array = masks[i]            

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

    def validate_epoch(self, val_loader) -> Dict[str, float]:
        """验证一个epoch，计算包括pq在内的实例分割指标"""
        self.model.eval()
        iou_threshold = self.config.get("checkpoint", {}).get("iou_threshold", 0.5)
        metrics_calculator = InstanceSegMetricsTorch(
            device=str(self.device),
            iou_threshold=iou_threshold
        )
        
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # 准备数据
                processed_data = self.prepare_data(batch)
                inputs = processed_data["input"]  # [B, C, H, W]
                targets = processed_data["targets"]
                
                # 前向传播
                predictions = self.model(inputs)  # [B, 3, H, W] (flow_y, flow_x, cell_prob)
                
                # 计算损失
                loss = self.compute_loss(predictions, targets)
                total_loss += loss.item()
                num_batches += 1
                
                # 后处理得到预测mask
                postprocessed = self.postprocess_predictions(predictions)
                pred_masks = postprocessed["pred_masks"]  # [B, H, W] numpy array
                
                # 获取真实mask
                gt_mask = targets["mask"]  # [B, 1, H, W] or [B, H, W]
                
                # 转换为numpy并处理维度
                if isinstance(gt_mask, torch.Tensor):
                    gt_mask_np = gt_mask.cpu().numpy()
                else:
                    gt_mask_np = gt_mask
                
                # 处理维度：确保是 [B, H, W] 格式
                if gt_mask_np.ndim == 4:  # [B, 1, H, W]
                    gt_mask_np = gt_mask_np.squeeze(1)  # [B, H, W]
                elif gt_mask_np.ndim == 3 and gt_mask_np.shape[1] == 1:  # [B, 1, H, W]
                    gt_mask_np = gt_mask_np.squeeze(1)  # [B, H, W]
                
                # 确保pred_masks是numpy数组
                if isinstance(pred_masks, torch.Tensor):
                    pred_masks = pred_masks.cpu().numpy()
                
                # 处理pred_masks维度
                if pred_masks.ndim == 4:  # [B, 1, H, W]
                    pred_masks = pred_masks.squeeze(1)  # [B, H, W]
                
                # 更新指标（逐样本计算）
                batch_size = pred_masks.shape[0]
                for b in range(batch_size):
                    pred_mask = pred_masks[b]  # [H, W]
                    gt_mask_single = gt_mask_np[b]  # [H, W]
                    
                    # 确保mask是整数类型（实例ID）
                    pred_mask = pred_mask.astype(np.int32)
                    gt_mask_single = gt_mask_single.astype(np.int32)
                    
                    # 更新指标
                    metrics_calculator.update(pred_mask, gt_mask_single)
        
        # 计算最终指标
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        instance_metrics = metrics_calculator.compute()
        
        # 合并所有指标
        metrics = {
            "loss": avg_loss,
            **instance_metrics,  # 包含 pq, sq, rq, f1, precision, recall, ap_50
            "dice": instance_metrics.get("f1", 0.0),  
            "iou": instance_metrics.get("sq", 0.0),  
            "precision": instance_metrics.get("precision", 0.0),
            "recall": instance_metrics.get("recall", 0.0),
            "specificity": 0.0,
            "hausdorff": 0.0,
        }
        
        return metrics
