"""
Cellpose Pipeline
专门处理Cellpose模型的Pipeline实现
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional
from tqdm import trange

from src.models.cellpose import dynamics, utils, plot
from src.utils import net_utils
from src.utils.transforms import normalize_img
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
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
        else:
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
        if self.device.type == "mps" and do_3D:
            models_logger.warning("MPS does not support 3D post-processing, switching to CPU")
            self.device = torch.device("cpu")
            changed_device_from = "mps"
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
            tqdm_out = utils.TqdmToLogger(models_logger, level=logging.INFO)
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
                if i==0 and nimg > 1:
                    masks = np.zeros((nimg, shape[1], shape[2]), outputs.dtype)
                if nimg > 1:
                    masks[i] = outputs
                else:
                    masks = outputs

            if stitch_threshold > 0 and nimg > 1:
                models_logger.info(
                    f"stitching {nimg} planes using stitch_threshold={stitch_threshold:0.3f} to make 3D masks"
                )
                masks = utils.stitch3D(masks, stitch_threshold=stitch_threshold)
                masks = utils.fill_holes_and_remove_small_masks(
                    masks, min_size=min_size)
            elif nimg > 1:
                models_logger.warning(
                    "3D stack used, but stitch_threshold=0 and do_3D=False, so masks are made per plane only"
                )

        flow_time = time.time() - tic
        if shape[0] > 1:
            models_logger.info("masks created in %2.2fs" % (flow_time))
        
        if changed_device_from is not None:
            models_logger.info("switching back to device %s" % self.device)
            self.device = torch.device(changed_device_from)
        return masks

    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        """Cellpose图像标准化"""
        # 将Tensor转换为NumPy进行标准化，然后转回Tensor
        image_np = image.detach().cpu().numpy()
        normalized_np = normalize_img(image_np, normalize=True, axis=0)

        # 将1通道图像转换为3通道（Cellpose期望3通道输入）
        if normalized_np.shape[1] == 1:  # [B, 1, H, W]
            # 复制单通道到3个通道
            normalized_np = np.repeat(normalized_np, 3, axis=1)  # [B, 3, H, W]

        return torch.from_numpy(normalized_np).to(image.device)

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

        return {
            "cell_probability": cell_prob,
            "binary_mask": binary_mask,
            "flow_y": flow_y,
            "flow_x": flow_x,
            "cellprob_threshold": self.cellprob_threshold,
            "flow_threshold": self.flow_threshold,
            "pred_masks": masks,
            # "pred_masks": [masks, [plot.dx_to_circ(dP), dP, cell_prob]],
        }

    def inference_dataset(self, dataset_name: str, data_loader, output_dir):
        """对指定数据集进行推理（Cellpose特定实现）

        Args:
            dataset_name: 数据集名称 ("train", "val", "test")
            data_loader: 数据加载器
            output_dir: 输出目录
        """
        self.model.eval()
        self.logger.info(f"开始推理 {dataset_name} 数据集...")

        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                # 准备数据
                processed_data = self.prepare_data(batch)
                inputs = processed_data["input"].to(self.device)

                # 模型大图推理
                predictions = net_utils.run_net_tiled(
                    self.model,
                    inputs,
                    batch_size=data_loader.batch_size,
                    augment=False,
                    tile_overlap=0.1,
                    bsize=256,
                )

                # 保存结果
                self.save_inference_results(batch, predictions, output_dir, batch_idx)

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
        Lz = predictions.shape[0]
        # 只保存masks
        for i, image_path in enumerate(image_paths):
            # 获取原图文件名（不含扩展名）
            original_name = Path(image_path).stem
            if Lz > 1:
                # Lz > 1, masks 是 (Lz, Ly, Lx), 正常索引
                current_mask = masks[i]
            else:
                # Lz == 1, masks 是 (Ly, Lx), 直接使用
                current_mask = masks

                # 现在 current_mask 是 (Ly, Lx)
            if isinstance(current_mask, torch.Tensor):
                mask_array = current_mask.cpu().numpy()
            else:
                mask_array = current_mask

            # 处理维度
            if mask_array.ndim == 3 and mask_array.shape[0] == 1:
                mask_array = mask_array[0]  # 去掉通道维度
            # 使用原图文件名保存mask
            mask_filename = f"{original_name}.png"
            cv2.imwrite(
                str(output_dir / mask_filename),
                mask_array,
            )

            self.logger.info(f"已保存mask: {mask_filename}")

        def validate_epoch(self, val_loader) -> Dict[str, float]:
            """
            重写 validate_epoch 以阻止 MetricPipeline 的二值分割指标运行。

            这个实现只计算真实的平均损失值 (loss)，
            并将所有其他（不适用于实例分割的）指标置为 0.0。

            Args:
                val_loader: 验证数据加载器

            Returns:
                Dict[str, float]: 验证指标字典
            """
            self.model.eval()
            total_loss = 0.0
            num_batches = 0

            with torch.no_grad():
                for i, batch in enumerate(val_loader):
                    try:
                        processed_data = self.prepare_data(batch)
                        inputs = processed_data["input"].to(self.device)
                        targets = processed_data["targets"]
                        predictions = self.model(inputs)

                        # 计算损失
                        loss = self.compute_loss(predictions, targets)
                        total_loss += loss.item()
                        num_batches += 1
                    except Exception as e:
                        self.logger.warning(f"验证批次 {i} 失败: {e}")
                        pass

            # 计算平均损失
            avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
            return {
                "loss": avg_loss,
                "dice": 0.0,
                "iou": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "specificity": 0.0,
                "hausdorff": 0.0,
            }
