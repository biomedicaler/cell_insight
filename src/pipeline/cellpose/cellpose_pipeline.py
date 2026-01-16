"""
Cellpose Pipeline
专门处理Cellpose模型的Pipeline实现
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional
from tqdm import trange, tqdm
import time

from src.models.cellpose import dynamics, utils, plot
from src.utils import net_utils, tta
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

        return {"input": image, "targets": targets, 'mask_path': data['mask_path']}

    def _compute_masks(self, shape, dP, cellprob, flow_threshold=0.4, cellprob_threshold=0.0,
                       min_size=15, max_size_fraction=0.4, niter=None,
                       do_3D=False, stitch_threshold=0.0, method='Euler'):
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
                device=self.device, method=method)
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
                    device=self.device, method=method)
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
                    stitch_threshold=self.stitch_threshold, do_3D=self.do_3D, method='Euler')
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

    def inference_dataset(self, dataset_name: str, data_loader, output_dir) -> Optional[Dict[str, Any]]:
        """对指定数据集进行推理（Cellpose特定实现）

        Args:
            dataset_name: 数据集名称 ("train", "val", "test")
            data_loader: 数据加载器
            output_dir: 输出目录

        Returns:
            Optional[Dict[str, Any]]: 推理结果字典，包含：
                - results: List[Dict[str, Any]] - 每个批次的预测结果
                    - pred_masks: np.ndarray - 预测的masks
                    - cell_probability: np.ndarray - 细胞概率
                    - binary_mask: np.ndarray - 二值化mask
                    - flow_y: np.ndarray - Y方向流场
                    - flow_x: np.ndarray - X方向流场
                - targets: List[Dict[str, Any]] - 每个批次的ground truth
                    - mask: torch.Tensor - 真实mask
                如果未实现metrics计算，返回None
        """
        self.model.eval()
        self.logger.info(f"开始推理 {dataset_name} 数据集...")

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

        # 初始化results为列表，用于存储所有批次的结果
        results = {
            'pred_mask': [],
            'cell_probability': [],
            'gt_mask': []
        }

        try:
            with torch.no_grad():
                # 添加进度条
                total_batches = len(data_loader)
                pbar = tqdm(
                    enumerate(data_loader),
                    total=total_batches,
                    desc=f"推理 {dataset_name}",
                    unit="batch",
                    leave=True
                )
                
                for batch_idx, batch in pbar:
                    processed_data = self.prepare_data(batch)
                    inputs = processed_data["input"]  
                    inputs_np = inputs.cpu().numpy()  
                    # inputs_inv = inputs_np.max() - inputs_np + inputs_np.min()

                    if self.ensemble_enabled and self.model_ensemble is not None:
                        pred_cpsam = net_utils.run_net_tiled(
                            self.model_ensemble,
                            inputs_np,
                            batch_size=data_loader.batch_size,
                            augment=False,  
                            tile_overlap=0.1,
                            bsize=256,
                        )
                        pred_lora = net_utils.run_net_tiled(
                            self.model,
                            inputs_np,
                            batch_size=data_loader.batch_size,
                            augment=False,  
                            tile_overlap=0.1,
                            bsize=256,
                        )
                        predictions = 0.3 * pred_cpsam + 0.7 * pred_lora
                    else:
                        predictions = net_utils.run_net_tiled(
                            self.model,
                            inputs_np,
                            batch_size=data_loader.batch_size,
                            augment=False,  
                            tile_overlap=0.1,
                            bsize=256,
                        )
                    

                    cell_prob = predictions[:, :, :, 2:3].squeeze(axis=3)
                    dP = predictions[:, :, :, 0:2].transpose((3, 0, 1, 2))
                    masks = self._compute_masks(cell_prob.shape, dP, cell_prob, flow_threshold=self.flow_threshold,
                                    cellprob_threshold=self.cellprob_threshold, min_size=self.min_size,
                                max_size_fraction=self.max_size_fraction, niter=self.niter,
                                stitch_threshold=self.stitch_threshold, do_3D=self.do_3D, method='Euler')   # Euler or RK4
                    
                    if masks.ndim == 3:
                        batch_size = masks.shape[0]
                        for i in range(batch_size):
                            results['pred_mask'].append(masks[i])
                            results['cell_probability'].append(cell_prob[i])
                            mask_path = processed_data.get('mask_path', None)
                            if isinstance(mask_path, (list, tuple)):
                                results['gt_mask'].append(mask_path[i] if i < len(mask_path) else mask_path[0])
                            else:
                                results['gt_mask'].append(mask_path)
                    else:
                        results['pred_mask'].append(masks)
                        results['cell_probability'].append(cell_prob)
                        mask_path = processed_data.get('mask_path', None)
                        if isinstance(mask_path, (list, tuple)):
                            results['gt_mask'].append(mask_path[0] if mask_path else None)
                        else:
                            results['gt_mask'].append(mask_path)

                    pbar.set_postfix({
                        '已处理': f"{batch_idx + 1}/{total_batches}",
                        '当前mask数': f"{len(results['pred_mask'])}"
                    })

                    self.save_inference_results(batch, masks, output_dir, batch_idx)
                
                pbar.close()

        finally:
            if original_target_size is not None:
                if isinstance(dataset, torch.utils.data.ConcatDataset):
                    for ds in dataset.datasets:
                        if hasattr(ds, 'transform_config'):
                            ds.transform_config["target_size"] = original_target_size
                elif hasattr(dataset, 'transform_config'):
                    dataset.transform_config["target_size"] = original_target_size

        self.logger.info(f"{dataset_name} 数据集推理完成")

        return results

    def save_inference_results(
        self,
        batch: Dict[str, Any],
        masks: Dict[str, Any],
        output_dir,
        batch_idx: int,
    ):
        """保存推理结果（Cellprob特定实现）- 只保存mask

        Args:
            batch: 原始批次数据
            masks: 模型预测结果[B,H,W,C], ndarray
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

        # 只保存masks
        for i, image_path in enumerate(image_paths):
            # 获取原图文件名（不含扩展名）
            original_name = Path(image_path).stem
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


