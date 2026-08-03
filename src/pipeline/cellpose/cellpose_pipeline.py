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
import threading
import queue
import os

from src.models.cellpose import dynamics, utils, plot
from src.utils import net_utils, tta
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
from ...evaluation.segmentation_metrics import InstanceSegMetricsTorch
import logging
from scipy.special import expit
from src.utils.transforms import (
    build_pixel_degradation_batch_plan,
    normalize_img,
    random_pixel_degradation,
)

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
        self.tile_bsize = int(
            pipeline_config.get(
                "bsize",
                config.get("model", {}).get("bsize", 256),
            )
        )

        transform_cfg = config.get("transform", {})
        self._degradation_cfg = transform_cfg.get("degradation", {})
        self._degradation_batch_level = bool(self._degradation_cfg.get("batch_level", False))

    def _model_tile_bsize(
        self,
        model: Optional[nn.Module] = None,
        default: Optional[int] = None,
    ) -> int:
        model = self.model if model is None else model
        bsize = getattr(model, "bsize", None)
        if bsize is None and hasattr(model, "_orig_mod"):
            bsize = getattr(model._orig_mod, "bsize", None)
        if bsize is not None:
            return int(bsize)
        return int(self.tile_bsize if default is None else default)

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
    
    def _normalize99_torch(self, tensor: torch.Tensor, lower: float = 0.01, upper: float = 0.99, gamma: float = 0.6) -> torch.Tensor:
        B, C, H, W = tensor.shape
        # 确保tensor是float类型，因为quantile需要float或double类型
        tensor = tensor.float()
        flat_tensor = tensor.view(B, C, -1)
        q = torch.tensor([lower, upper], device=tensor.device, dtype=tensor.dtype)
        quantiles = torch.quantile(flat_tensor, q, dim=-1, keepdim=True) 
        p_lower = quantiles[0]
        p_upper = quantiles[1]
        diff = p_upper - p_lower
        diff = torch.where(diff < 1e-6, torch.ones_like(diff), diff) 
        p_lower = p_lower.view(B, C, 1, 1)
        diff = diff.view(B, C, 1, 1)
        normalized = (tensor - p_lower) / diff
        normalized = torch.clamp(normalized, 0.0, 1.0)
        normalized = torch.pow(normalized, gamma)
        
        return normalized
    
    def _normalize99_numpy(self, array: np.ndarray, lower: float = 0.01, upper: float = 0.99, gamma: float = 0.6) -> np.ndarray:
        B, C, H, W = array.shape
        # 确保array是float类型，因为quantile需要float或double类型
        array = array.astype(np.float32)
        flat_array = array.reshape(B, C, -1)
        quantiles = np.quantile(flat_array, [lower, upper], axis=-1, keepdims=True)
        p_lower = quantiles[0]
        p_upper = quantiles[1]
        diff = p_upper - p_lower
        diff = np.where(diff < 1e-6, np.ones_like(diff), diff)
        p_lower = p_lower.reshape(B, C, 1, 1)
        diff = diff.reshape(B, C, 1, 1)
        normalized = (array - p_lower) / diff
        normalized = np.clip(normalized, 0.0, 1.0)
        # 应用gamma变换
        normalized = np.power(normalized, gamma)
        
        return normalized


    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """准备Cellpose数据

        Args:
            data: 原始数据字典，包含 'image', 'mask', 'flow' 等

        Returns:
            Dict[str, Any]: 处理后的数据
        """
        image = data["image"]
        label = data["label"]
        label_type = data.get("label_type", "mask")

        label_type_str = (
            label_type[0] if isinstance(label_type, (list, tuple)) else label_type
        )
        if label_type_str == "flow_labels":
            # flow_labels格式: [cell_prob, flow_y, flow_x]
            mask = label[:, 0:1]  
            flow = label[:, 1:3] 
        else:  
            mask = self._normalize99_torch(label)
            # mask = label
            flow = data.get("flow", None) 

        if not isinstance(image, torch.Tensor):
            raise ValueError(f"数据应该是 torch.Tensor，但得到 {type(image)}。请检查 DataLoader 配置。")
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

        # if image.ndim == 4 and image.shape[1] > 1:
        #     image = image[:, 0:1, :, :]
        image = image.to(self.device, non_blocking=True).float()
        mask = mask.to(self.device, non_blocking=True).float()
        
        if flow is not None:
            if not isinstance(flow, torch.Tensor):
                flow = torch.from_numpy(flow).to(self.device, non_blocking=True).float()
            else:
                flow = flow.to(self.device, non_blocking=True).float()

        if self.normalize:
            image = self._normalize_image(image)
        targets = {"mask": mask}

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
            lbl = torch.cat(
                [
                    mask_target,  # cellprob
                    flow_target[:, 0:1],  # flowsY
                    flow_target[:, 1:2],  # flowsX
                ],
                dim=1,
            )

            loss = self._loss_fn_seg(lbl, predictions, self.device)
        else:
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
        predictions_np = predictions.detach().cpu().contiguous().float().numpy()
        cell_prob = predictions_np[:, 2:3].squeeze(axis=1)
        dP = predictions_np[:, 0:2].transpose((1, 0, 2, 3))
        flow_y = predictions_np[:, 0:1].squeeze(axis=1)
        flow_x = predictions_np[:, 1:2].squeeze(axis=1)

        binary_mask = (cell_prob > self.cellprob_threshold).astype(np.float32)
        masks = self._compute_masks(
            cell_prob.shape, dP, cell_prob, 
            flow_threshold=self.flow_threshold,
            cellprob_threshold=self.cellprob_threshold, 
            min_size=self.min_size,
            max_size_fraction=self.max_size_fraction, 
            niter=self.niter,
            stitch_threshold=self.stitch_threshold, 
            do_3D=self.do_3D, 
            method='Euler'
        )
        results = {
            "cell_probability": cell_prob,
            "binary_mask": binary_mask,
            "flow_y": flow_y,
            "flow_x": flow_x,
            "cellprob_threshold": self.cellprob_threshold,
            "flow_threshold": self.flow_threshold,
            "pred_masks": masks,
        }
        return results

    def inference_dataset(self, dataset_name: str, data_loader, output_dir) -> Optional[Dict[str, Any]]:
        """对指定数据集进行推理
        Stage A (主线程-GPU):  prepare_data + run_net_tiled / _cascade_inference
                               → 产出 cell_prob, dP → 放入 PostProcess_Queue
        Stage B (多线程-CPU):  _compute_masks（多个worker并行处理）
                               → 产出 masks → 放入 IO_Queue
        Stage C (单线程-I/O):  save_inference_results → cv2.imwrite 写磁盘
        Args:
            dataset_name: 数据集名称 ("train", "val", "test")
            data_loader: 数据加载器
            output_dir: 输出目录
        Returns:
            Optional[Dict[str, Any]]: 推理结果字典
        """
        self.model.eval()
        self.logger.info(f"开始推理 {dataset_name} 数据集...")

        original_target_size = None
        dataset = data_loader.dataset
        if isinstance(dataset, torch.utils.data.ConcatDataset):
            for ds in dataset.datasets:
                if hasattr(ds, '_target_size'):
                    if original_target_size is None:
                        original_target_size = ds._target_size
                    ds._target_size = None
        elif hasattr(dataset, '_target_size'):
            original_target_size = dataset._target_size
            dataset._target_size = None

        online_metrics = (
            bool(getattr(self, "enable_metrics", False))
            and hasattr(self, "update_inference_metric_batch")
            and hasattr(self, "finalize_inference_metrics")
        )
        if online_metrics:
            self.reset()
        metrics_lock = threading.Lock()
        metric_counts = {"success": 0, "failed": 0, "skipped": 0}

        total_batches = len(data_loader)
        postprocess_done = [0]
        io_done = [0]
        counter_lock = threading.Lock()

        num_cpu_workers = min(os.cpu_count() or 4, 4)
        postprocess_queue = queue.Queue(maxsize=num_cpu_workers * 2)
        io_queue = queue.Queue(maxsize=num_cpu_workers * 2)

        error_event = threading.Event()
        worker_errors = []
        errors_lock = threading.Lock()

        save_results = self.inference_config.get("save_results", True)

        self.logger.info(
            f"流水线配置: CPU后处理线程={num_cpu_workers}, "
            f"PostProcess队列={num_cpu_workers * 2}, IO队列={num_cpu_workers * 2}"
        )

        # ------------------------------------------------------------------ #
        #  Stage B: CPU 后处理 workers — _compute_masks                       #
        # ------------------------------------------------------------------ #
        def _postprocess_worker():
            while True:
                if error_event.is_set():
                    return
                try:
                    item = postprocess_queue.get(timeout=2.0)
                except queue.Empty:
                    continue
                if item is None:
                    return

                try:
                    batch_idx, cell_prob, dP, mask_path, image_paths, shape = item

                    masks = self._compute_masks(
                        shape, dP, cell_prob,
                        flow_threshold=self.flow_threshold,
                        cellprob_threshold=self.cellprob_threshold,
                        min_size=self.min_size,
                        max_size_fraction=self.max_size_fraction,
                        niter=self.niter,
                        stitch_threshold=self.stitch_threshold,
                        do_3D=self.do_3D,
                        method='Euler'
                    )

                    if online_metrics:
                        with metrics_lock:
                            counts = self.update_inference_metric_batch(
                                masks,
                                mask_path,
                                cellprob=cell_prob,
                                batch_idx=batch_idx,
                            )
                            for key in metric_counts:
                                metric_counts[key] += counts[key]

                    with counter_lock:
                        postprocess_done[0] += 1

                    while not error_event.is_set():
                        try:
                            io_queue.put(
                                ({'image_path': image_paths}, masks, batch_idx),
                                timeout=2.0
                            )
                            break
                        except queue.Full:
                            continue

                except Exception as e:
                    with errors_lock:
                        worker_errors.append(e)
                    error_event.set()
                    logger.exception(f"Stage B 后处理错误 (batch {batch_idx})")
                    return

        # ------------------------------------------------------------------ #
        #  Stage C: I/O 存储 worker — save_inference_results                  #
        # ------------------------------------------------------------------ #
        def _io_worker():
            while True:
                if error_event.is_set():
                    return
                try:
                    item = io_queue.get(timeout=2.0)
                except queue.Empty:
                    continue
                if item is None:
                    return

                try:
                    batch_dict, masks, batch_idx = item
                    if save_results:
                        self.save_inference_results(batch_dict, masks, output_dir, batch_idx)
                    with counter_lock:
                        io_done[0] += 1
                except Exception as e:
                    with errors_lock:
                        worker_errors.append(e)
                    error_event.set()
                    logger.exception(f"Stage C I/O错误 (batch {batch_idx})")
                    return

        # ---- 启动 Stage B & Stage C 线程 ----
        b_threads = [
            threading.Thread(target=_postprocess_worker, daemon=True, name=f"postprocess-{i}")
            for i in range(num_cpu_workers)
        ]
        for t in b_threads:
            t.start()

        c_thread = threading.Thread(target=_io_worker, daemon=True, name="io-consumer")
        c_thread.start()

        try:
            # ------------------------------------------------------------ #
            #  Stage A: GPU 生产者（主线程）                                  #
            #  prepare_data → run_net_tiled / _cascade_inference             #
            #  产出 cell_prob, dP → 放入 PostProcess_Queue                   #
            # ------------------------------------------------------------ #
            with torch.no_grad():
                pbar = tqdm(
                    enumerate(data_loader), total=total_batches,
                    desc=f"推理 {dataset_name}", unit="batch",
                    leave=True, mininterval=2.0
                )

                for batch_idx, batch in pbar:
                    if error_event.is_set():
                        break

                    processed_data = self.prepare_data(batch)
                    inputs = processed_data["input"]
                    mask = processed_data["targets"]["mask"]

                    if self.ensemble_enabled and self.model1 is not None:
                        predictions = self._cascade_inference(inputs, data_loader.batch_size)
                    else:
                        inputs_np = inputs.cpu().contiguous().numpy()
                        mask_np = mask.cpu().contiguous().numpy()
                        # # zeros_ch = np.zeros_like(inputs_np)
                        # model_input = np.concatenate(
                        #     [inputs_np, zeros_ch, zeros_ch],
                        #     axis=1,
                        # ).astype(np.float32)
                        # inputs_np[:, 1:2, :, :] = mask_np * 0.5

                        predictions = net_utils.run_net_tiled(
                            self.model, inputs_np,
                            batch_size=data_loader.batch_size,
                            augment=False,
                            tile_overlap=0.1,
                            bsize=self._model_tile_bsize(self.model),
                        )

                    cell_prob = predictions[:, :, :, 2:3].squeeze(axis=3)
                    dP = predictions[:, :, :, 0:2].transpose((3, 0, 1, 2))
                    mask_path = processed_data.get('mask_path', None)
                    image_paths = batch.get("image_path", [])

                    while not error_event.is_set():
                        try:
                            postprocess_queue.put(
                                (batch_idx, cell_prob, dP, mask_path,
                                 image_paths, cell_prob.shape),
                                timeout=2.0
                            )
                            break
                        except queue.Full:
                            continue

                    pbar.set_postfix({
                        'GPU': f"{batch_idx + 1}/{total_batches}",
                        'Mask': f"{postprocess_done[0]}",
                        'IO': f"{io_done[0]}"
                    })

                pbar.close()

            # ---- GPU 阶段结束，发送哨兵通知 Stage B 退出 ----
            for _ in range(num_cpu_workers):
                postprocess_queue.put(None)
            for t in b_threads:
                t.join()

            # ---- Stage B 全部完成，发送哨兵通知 Stage C 退出（单 worker） ----
            io_queue.put(None)
            c_thread.join()

            if worker_errors:
                raise worker_errors[0]

        except Exception:
            # 出错时清空两个队列，避免 worker 阻塞在 put/get 上无法退出
            error_event.set()
            for q in (postprocess_queue, io_queue):
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
            for _ in range(num_cpu_workers):
                try:
                    postprocess_queue.put_nowait(None)
                except queue.Full:
                    pass
            try:
                io_queue.put_nowait(None)
            except queue.Full:
                pass
            for t in b_threads:
                t.join(timeout=5.0)
            c_thread.join(timeout=5.0)
            raise

        finally:
            if original_target_size is not None:
                if isinstance(dataset, torch.utils.data.ConcatDataset):
                    for ds in dataset.datasets:
                        if hasattr(ds, '_target_size'):
                            ds._target_size = original_target_size
                elif hasattr(dataset, '_target_size'):
                    dataset._target_size = original_target_size

        self.logger.info(
            f"{dataset_name} 数据集推理完成 | "
            f"GPU={total_batches}, Mask={postprocess_done[0]}, IO={io_done[0]}"
        )

        if online_metrics:
            return {
                "metrics": self.finalize_inference_metrics(
                    success=metric_counts["success"],
                    failed=metric_counts["failed"],
                    skipped=metric_counts["skipped"],
                )
            }
        return None

    def _cascade_inference(self, inputs: torch.Tensor, batch_size: int) -> np.ndarray:
        """级联推理：数据先经过model1，model1的输出再经过cellpose模型
        
        Args:
            inputs: 输入图像 [B, C, H, W] tensor on device
            batch_size: 批次大小
            
        Returns:
            np.ndarray: 最终预测结果 [B, H, W, 3] (flow_y, flow_x, cell_prob)
        """
        pad_width = 128
        
        # 对输入进行反射填充，减少边缘效应
        inputs_padded = torch.nn.functional.pad(
            inputs, 
            pad=(pad_width, pad_width, pad_width, pad_width),  # (left, right, top, bottom)
            mode='reflect')
        
        inputs_padded = inputs_padded.cpu().contiguous().numpy()
        predictions = net_utils.run_net_tiled(
            self.model1,
            inputs_padded,
            batch_size=batch_size,
            augment=False,  
            tile_overlap=0.1,
            bsize=self._model_tile_bsize(self.model1, default=256),
        )
        if predictions.ndim == 4:
            predictions = predictions[:, pad_width:-pad_width, pad_width:-pad_width, :]
        elif predictions.ndim == 3:
            predictions = predictions[pad_width:-pad_width, pad_width:-pad_width, :]

        
        model1_output = np.maximum(predictions, 0)
        model1_output = model1_output.transpose((0, 3, 1, 2))
        inputs_np = inputs.cpu().contiguous().numpy()
        zeros_ch = np.zeros_like(inputs_np)
        model_input = np.concatenate(
            [inputs_np, 0.5 * model1_output, zeros_ch],
            axis=1,
        ).astype(np.float32)

        predictions = net_utils.run_net_tiled(
            self.model,
            model_input,
            batch_size=batch_size,
            augment=False,  
            tile_overlap=0.1,
            bsize=self._model_tile_bsize(self.model),
        )
        
        return predictions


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

        output_dir = Path(output_dir)
        if not output_dir.exists():
            output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = batch.get("image_path", batch.get("image_pth", []))
        if isinstance(image_paths, (str, Path)):
            image_paths = [image_paths]
        if not image_paths:
            self.logger.warning(f"批次 {batch_idx} 没有图像路径信息")
            return

        save_to_image_dir = bool(self.inference_config.get("save_to_image_dir", True))
        pred_dir_name = str(self.inference_config.get("pred_dir_name", "cellpose-pred"))

        for i, image_path in enumerate(image_paths):
            image_path_obj = Path(image_path)
            if isinstance(masks, torch.Tensor):
                mask_array = masks[i].cpu().numpy()
            else:
                mask_array = masks[i]            

            if mask_array.ndim == 3 and mask_array.shape[0] == 1:
                mask_array = mask_array[0]  

            if save_to_image_dir:
                save_path = image_path_obj.parent.parent / pred_dir_name / f"{image_path_obj.stem}.tif"
            else:
                save_path = output_dir / f"{image_path_obj.stem}.tif"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), mask_array)
