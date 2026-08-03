import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import logging
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import ConcatDataset, default_collate
from tqdm import tqdm, trange

from src.models.cellpose import dynamics, utils
from src.utils import net_utils
from src.visualization.visualization import _generate_sample_visualizations_instance

from ..instance_metrics_pipeline import InstanceMetricPipeline
from ...models.registry import register_pipeline
import wandb


logger = logging.getLogger(__name__)


@register_pipeline("cellpose_v2")
class CellposePipelineV2(InstanceMetricPipeline):
    """Cellpose 推理专用 Pipeline

    工作流（由 ``BasePipeline.run_inference`` 统一驱动）::

        setup_model(model)                  # 加载网络
        run_inference(checkpoint_path)      # 加载权重 → 依次处理 train/val/test
            ├── on_inference_start(split)      # 计时、初始化 wandb
            ├── inference_dataset(...)          # GPU→CPU→IO 三阶段流水线 (存 .tif mask)
            ├── compute_inference_metrics(...)  # 父类 InstanceMetricPipeline 提供
            └── on_inference_end(split, metrics)# 上传 metrics + 抽样可视化
        on_inference_completion()           # 总结 + finish wandb
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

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

        # 可视化配置
        vis_cfg = config.get("visualization", {})
        self.enable_visualization = bool(vis_cfg.get("enabled", True))
        self.val_visual_images = int(vis_cfg.get("val_visual_images", 4))
        self.test_visual_images = int(vis_cfg.get("test_visual_images", 4))
        self.train_visual_images = int(vis_cfg.get("train_visual_images", 0))
        self.inference_visualize_all = bool(
            vis_cfg.get("inference_visualize_all", True)
        )
        self.inference_visual_max_images = int(
            vis_cfg.get("inference_visual_max_images", 0)
        )
        self.inference_visual_log_batch_size = max(
            1,
            int(vis_cfg.get("inference_visual_log_batch_size", 16)),
        )
        flow_freq_cfg = vis_cfg.get("flow_frequency", {})
        self.flow_frequency_vis_enabled = bool(flow_freq_cfg.get("enabled", True))
        self.flow_frequency_max_images = int(flow_freq_cfg.get("max_images", 0))
        self.flow_frequency_high_freq_cutoff = float(
            flow_freq_cfg.get("high_freq_cutoff", 0.35)
        )
        self.flow_frequency_use_hann = bool(
            flow_freq_cfg.get("use_hann_window", True)
        )
        self.flow_frequency_subtract_mean = bool(
            flow_freq_cfg.get("subtract_mean", True)
        )

        # wandb 配置
        self.wandb_config = config.get("wandb", {})
        self.enable_wandb_logging = bool(self.wandb_config.get("enabled", True))
        self.project_name = self.wandb_config.get("project", "cellinsight")
        self.experiment_name = self.wandb_config.get("name", None)
        self.tags = self.wandb_config.get("tags", [])
        self.entity = self.wandb_config.get("entity", None)
        self.wandb_run = None

        # 推理计时
        self.inference_start_time: Optional[float] = None
        self.inference_times: Dict[str, float] = {}

    def _model_tile_bsize(
        self,
        model: Optional[torch.nn.Module] = None,
        default: Optional[int] = None,
    ) -> int:
        model = self.model if model is None else model
        bsize = getattr(model, "bsize", None)
        if bsize is None and hasattr(model, "_orig_mod"):
            bsize = getattr(model._orig_mod, "bsize", None)
        if bsize is not None:
            return int(bsize)
        return int(self.tile_bsize if default is None else default)

    # ================================================================== #
    #  数据准备（仅推理所需；不含 degradation/训练增强）
    # ================================================================== #
    def _normalize99_torch(
        self,
        tensor: torch.Tensor,
        lower: float = 0.01,
        upper: float = 0.99,
        gamma: float = 0.6,
    ) -> torch.Tensor:
        B, C, H, W = tensor.shape
        tensor = tensor.float()
        flat = tensor.view(B, C, -1)
        q = torch.tensor([lower, upper], device=tensor.device, dtype=tensor.dtype)
        quantiles = torch.quantile(flat, q, dim=-1, keepdim=True)
        p_lower = quantiles[0]
        p_upper = quantiles[1]
        diff = p_upper - p_lower
        diff = torch.where(diff < 1e-6, torch.ones_like(diff), diff)
        p_lower = p_lower.view(B, C, 1, 1)
        diff = diff.view(B, C, 1, 1)
        normalized = (tensor - p_lower) / diff
        normalized = torch.clamp(normalized, 0.0, 1.0)
        return torch.pow(normalized, gamma)

    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        image = data["image"]
        label = data["label"]
        label_type = data.get("label_type", "mask")
        label_type_str = (
            label_type[0] if isinstance(label_type, (list, tuple)) else label_type
        )

        if label_type_str == "flow_labels":
            if label.shape[1] < 3:
                raise ValueError(
                    "label_type='flow_labels' 需要 label 为 [mask, flow_y, flow_x]"
                )
            mask = label[:, 0:1]
            flow = label[:, 1:3]
        else:
            mask = label
            flow = data.get("flow", None)

        if not isinstance(image, torch.Tensor):
            raise ValueError(
                f"数据应该是 torch.Tensor，但得到 {type(image)}。请检查 DataLoader 配置。"
            )
        if image.ndim == 3:
            image = image.unsqueeze(0)
        image = image.to(self.device, non_blocking=True).float()
        mask = mask.to(self.device, non_blocking=True).float()
        if flow is not None:
            if not isinstance(flow, torch.Tensor):
                flow = torch.from_numpy(flow).to(self.device, non_blocking=True).float()
            else:
                flow = flow.to(self.device, non_blocking=True).float()
            if flow.ndim == 3:
                flow = flow.unsqueeze(0)
            if flow.shape[1] >= 3:
                # Some datasets store flow labels as [instance_mask, flow_y, flow_x].
                # Frequency diagnostics should only compare the vector field channels.
                flow = flow[:, 1:3]
            elif flow.shape[1] != 2:
                raise ValueError(
                    f"flow 需要为 [flow_y, flow_x] 或 [mask, flow_y, flow_x]，实际通道数={flow.shape[1]}"
                )

        targets = {"mask": mask}
        if flow is not None:
            targets["flow"] = flow

        return {
            "input": image,
            "targets": targets,
            "mask_path": data.get("mask_path"),
        }

    @staticmethod
    def _cellpose_model_input(inputs: torch.Tensor) -> np.ndarray:
        """Build the 3-channel input distribution used by the training pipeline."""
        inputs_np = inputs.detach().cpu().contiguous().numpy()
        if inputs_np.shape[1] >= 3:
            model_input = inputs_np[:, :3]
        elif inputs_np.shape[1] == 2:
            third = inputs_np.mean(axis=1, keepdims=True)
            model_input = np.concatenate([inputs_np, third], axis=1)
        elif inputs_np.shape[1] == 1:
            model_input = np.repeat(inputs_np, 3, axis=1)
        else:
            raise ValueError(f"输入通道数必须 >=1，实际为 {inputs_np.shape[1]}")
        return model_input.astype(np.float32, copy=False)

    # ================================================================== #
    #  训练接口占位（推理专用 pipeline 不支持训练）
    # ================================================================== #
    def compute_loss(self, predictions, targets):  # pragma: no cover - inference only
        raise NotImplementedError(
            "CellposePipelineV2 仅用于推理，不支持 compute_loss。"
            "如需训练，请使用 'cellpose' 或 'wandb_cellpose' pipeline。"
        )

    def validate_epoch(self, val_loader, use_ema: bool = True, split: str = "val"):  # pragma: no cover
        raise NotImplementedError(
            "CellposePipelineV2 仅用于推理，不支持 validate_epoch。"
            "请使用 run_inference() 触发推理 + 指标计算。"
        )

    # ================================================================== #
    #  Cellpose 后处理核心
    # ================================================================== #
    def _compute_masks(
        self,
        shape,
        dP,
        cellprob,
        flow_threshold=0.4,
        cellprob_threshold=0.0,
        min_size=15,
        max_size_fraction=0.4,
        niter=None,
        do_3D=False,
        stitch_threshold=0.0,
        method="Euler",
    ):
        Lz, Ly, Lx = shape[:3]
        tic = time.time()
        if do_3D:
            masks = dynamics.resize_and_compute_masks(
                dP, cellprob,
                niter=niter,
                cellprob_threshold=cellprob_threshold,
                flow_threshold=flow_threshold,
                do_3D=do_3D,
                min_size=min_size,
                max_size_fraction=max_size_fraction,
                resize=shape[:3]
                if (np.array(dP.shape[-3:]) != np.array(shape[:3])).sum()
                else None,
                device=self.device,
                method=method,
            )
        else:
            nimg = shape[0]
            Ly0, Lx0 = cellprob[0].shape
            resize = None if Ly0 == Ly and Lx0 == Lx else [Ly, Lx]
            tqdm_out = utils.TqdmToLogger(logger, level=logging.INFO)
            iterator = trange(nimg, file=tqdm_out, mininterval=30) if nimg > 1 else range(nimg)
            masks = None
            for i in iterator:
                min_size0 = min_size if stitch_threshold == 0 or nimg == 1 else -1
                outputs = dynamics.resize_and_compute_masks(
                    dP[:, i], cellprob[i],
                    niter=niter,
                    cellprob_threshold=cellprob_threshold,
                    flow_threshold=flow_threshold,
                    resize=resize,
                    min_size=min_size0,
                    max_size_fraction=max_size_fraction,
                    device=self.device,
                    method=method,
                )
                if masks is None:
                    masks = np.zeros((nimg, shape[1], shape[2]), outputs.dtype)
                masks[i] = outputs

            if stitch_threshold > 0 and nimg > 1:
                logger.info(
                    f"stitching {nimg} planes using stitch_threshold={stitch_threshold:0.3f}"
                )
                masks = utils.stitch3D(masks, stitch_threshold=stitch_threshold)
                masks = utils.fill_holes_and_remove_small_masks(masks, min_size=min_size)

        if shape[0] > 1:
            logger.info("masks created in %2.2fs" % (time.time() - tic))
        return masks

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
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
            method="Euler",
        )
        return {
            "cell_probability": cell_prob,
            "binary_mask": binary_mask,
            "flow_y": flow_y,
            "flow_x": flow_x,
            "cellprob_threshold": self.cellprob_threshold,
            "flow_threshold": self.flow_threshold,
            "pred_masks": masks,
        }

    # ================================================================== #
    #  推理主流程：GPU → CPU → IO 三阶段流水线
    # ================================================================== #
    def inference_dataset(
        self, dataset_name: str, data_loader, output_dir
    ) -> Optional[Dict[str, Any]]:
        self.model.eval()
        self.logger.info(f"开始推理 {dataset_name} 数据集...")

        original_target_size = None
        dataset = data_loader.dataset
        if isinstance(dataset, ConcatDataset):
            for ds in dataset.datasets:
                if hasattr(ds, "_target_size"):
                    if original_target_size is None:
                        original_target_size = ds._target_size
                    ds._target_size = None
        elif hasattr(dataset, "_target_size"):
            original_target_size = dataset._target_size
            dataset._target_size = None

        online_metrics = bool(getattr(self, "enable_metrics", False))
        if online_metrics:
            self.reset()
        metrics_lock = threading.Lock()
        metric_counts = {"success": 0, "failed": 0, "skipped": 0}

        total_batches = len(data_loader)
        postprocess_done = [0]
        io_done = [0]
        counter_lock = threading.Lock()

        num_cpu_workers = min(os.cpu_count() or 4, 4)
        postprocess_queue: queue.Queue = queue.Queue(maxsize=num_cpu_workers * 2)
        io_queue: queue.Queue = queue.Queue(maxsize=num_cpu_workers * 2)

        error_event = threading.Event()
        worker_errors: List[Exception] = []
        errors_lock = threading.Lock()

        save_results = self.inference_config.get("save_results", True)

        self.logger.info(
            f"流水线配置: CPU后处理线程={num_cpu_workers}, "
            f"PostProcess队列={num_cpu_workers * 2}, IO队列={num_cpu_workers * 2}, "
            f"保存图像={save_results}"
        )

        # Stage B: CPU 后处理 _compute_masks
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
                        method="Euler",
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
                                ({"image_path": image_paths}, masks, batch_idx),
                                timeout=2.0,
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

        # Stage C: IO 保存 mask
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
                        self.save_inference_results(
                            batch_dict, masks, output_dir, batch_idx
                        )
                    with counter_lock:
                        io_done[0] += 1
                except Exception as e:
                    with errors_lock:
                        worker_errors.append(e)
                    error_event.set()
                    logger.exception(f"Stage C I/O错误 (batch {batch_idx})")
                    return

        b_threads = [
            threading.Thread(target=_postprocess_worker, daemon=True, name=f"postprocess-{i}")
            for i in range(num_cpu_workers)
        ]
        for t in b_threads:
            t.start()
        c_thread = threading.Thread(target=_io_worker, daemon=True, name="io-consumer")
        c_thread.start()

        try:
            with torch.no_grad():
                pbar = tqdm(
                    enumerate(data_loader), total=total_batches,
                    desc=f"推理 {dataset_name}", unit="batch",
                    leave=True, mininterval=2.0,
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
                        model_input = self._cellpose_model_input(inputs)
                        predictions = net_utils.run_net_tiled(
                            self.model, model_input,
                            batch_size=data_loader.batch_size,
                            augment=False,
                            tile_overlap=0.1,
                            bsize=self._model_tile_bsize(self.model),
                        )

                    cell_prob = predictions[:, :, :, 2:3].squeeze(axis=3)
                    dP = predictions[:, :, :, 0:2].transpose((3, 0, 1, 2))
                    mask_path = processed_data.get("mask_path", None)
                    image_paths = batch.get("image_path", [])

                    while not error_event.is_set():
                        try:
                            postprocess_queue.put(
                                (batch_idx, cell_prob, dP, mask_path,
                                 image_paths, cell_prob.shape),
                                timeout=2.0,
                            )
                            break
                        except queue.Full:
                            continue

                    pbar.set_postfix(
                        {
                            "GPU": f"{batch_idx + 1}/{total_batches}",
                            "Mask": f"{postprocess_done[0]}",
                            "IO": f"{io_done[0]}",
                        }
                    )
                pbar.close()

            for _ in range(num_cpu_workers):
                postprocess_queue.put(None)
            for t in b_threads:
                t.join()
            io_queue.put(None)
            c_thread.join()

            if worker_errors:
                raise worker_errors[0]

        except Exception:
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
                if isinstance(dataset, ConcatDataset):
                    for ds in dataset.datasets:
                        if hasattr(ds, "_target_size"):
                            ds._target_size = original_target_size
                elif hasattr(dataset, "_target_size"):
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
        pad_width = 128
        inputs_padded = torch.nn.functional.pad(
            inputs[:,0:1,:,:], pad=(pad_width, pad_width, pad_width, pad_width), mode="reflect"
        )
        inputs_padded = inputs_padded.cpu().contiguous().numpy()
        predictions = net_utils.run_net_tiled(
            self.model1, inputs_padded,
            batch_size=batch_size,
            augment=False,
            tile_overlap=0.1,
            bsize=self._model_tile_bsize(self.model1, default=256),
        )
        if predictions.ndim == 4:
            predictions = predictions[:, pad_width:-pad_width, pad_width:-pad_width, :]
        elif predictions.ndim == 3:
            predictions = predictions[pad_width:-pad_width, pad_width:-pad_width, :]

        model1_output = np.maximum(predictions, 0).transpose((0, 3, 1, 2))
        inputs_np = inputs[:,0:1,:,:].cpu().contiguous().numpy()
        zeros_ch = np.zeros_like(inputs_np)
        model_input = np.concatenate(
            [inputs_np, 0.5 * model1_output, zeros_ch],
            axis=1,
        ).astype(np.float32)

        return net_utils.run_net_tiled(
            self.model, model_input,
            batch_size=batch_size,
            augment=False,
            tile_overlap=0.1,
            bsize=self._model_tile_bsize(self.model),
        )

    def save_inference_results(
        self,
        batch: Dict[str, Any],
        masks: np.ndarray,
        output_dir,
        batch_idx: int,
    ):
        """将一个 batch 的预测 mask 写入磁盘（每张图一个 .tif）"""
        output_dir = Path(output_dir)
        if not output_dir.exists():
            output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = batch.get("image_path", [])
        if not image_paths:
            self.logger.warning(f"批次 {batch_idx} 没有图像路径信息")
            return

        for i, image_path in enumerate(image_paths):
            original_name = Path(image_path).stem
            mask_array = masks[i].cpu().numpy() if isinstance(masks, torch.Tensor) else masks[i]
            if mask_array.ndim == 3 and mask_array.shape[0] == 1:
                mask_array = mask_array[0]
            cv2.imwrite(str(output_dir / f"{original_name}.tif"), mask_array)

    # ================================================================== #
    #  WandB
    # ================================================================== #
    def _wandb_enabled(self) -> bool:
        return (
            self.enable_wandb_logging
            and wandb is not None
            and self.wandb_run is not None
        )

    def _init_wandb(self, mode: str = "train"):
        if not self.enable_wandb_logging or wandb is None:
            return
        if self.wandb_run is not None:
            return
        try:
            if mode == "inference":
                project_name = f"{self.project_name}-inference"
            else:
                project_name = self.project_name
            self.wandb_run = wandb.init(
                project=project_name,
                name=self.experiment_name,
                tags=self.tags,
                config=self.config,
                entity=self.entity,
                reinit=True,
            )
            logger.info(f"✅ wandb初始化成功: {project_name}")
            self._log_model_info()
        except Exception as e:
            logger.warning(f"❌ wandb初始化失败: {e}")
            self.enable_wandb_logging = False

    def _log_model_info(self):
        if not self._wandb_enabled() or self.model is None:
            return
        try:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            )
            wandb.summary.update(
                {
                    "model/total_parameters": total_params,
                    "model/trainable_parameters": trainable_params,
                    "model/model_size_mb": total_params * 4 / (1024 * 1024),
                }
            )
        except Exception as e:
            logger.warning(f"记录模型信息失败: {e}")

    def finish(self):
        if self.wandb_run is not None and wandb is not None:
            try:
                wandb.finish()
                logger.info("✅ wandb会话已关闭")
            except Exception as e:
                logger.warning(f"关闭wandb会话失败: {e}")
            finally:
                self.wandb_run = None

    def __del__(self):
        try:
            self.finish()
        except Exception:
            pass

    # ================================================================== #
    #  可视化（推理阶段抽样）
    # ================================================================== #
    def _get_loader_by_split(self, split: str):
        if self.data_manager is None:
            return None
        if split == "train":
            return self.data_manager.create_train_loader()
        if split == "val":
            return self.data_manager.create_val_loader()
        if split == "test":
            return self.data_manager.create_test_loader()
        return None

    def _select_visualization_indices(self, dataset, max_images: int) -> List[int]:
        if dataset is None or len(dataset) == 0 or max_images <= 0:
            return []

        if self.inference_visualize_all:
            n = len(dataset)
            if self.inference_visual_max_images > 0:
                n = min(n, self.inference_visual_max_images)
            return list(range(n))

        k = min(max_images, len(dataset))
        seed = self.config.get("seed")
        rng = np.random.default_rng(seed if seed is not None else None)
        return rng.choice(len(dataset), size=k, replace=False).tolist()

    @staticmethod
    def _get_sample_path(image_paths: Any, index: int) -> Optional[Any]:
        if isinstance(image_paths, (list, tuple)) and index < len(image_paths):
            return image_paths[index]
        if image_paths:
            return image_paths
        return None

    @staticmethod
    def _prepare_raw_image_for_visualization(image: np.ndarray) -> Optional[np.ndarray]:
        arr = np.asarray(image)
        arr = np.squeeze(arr)
        while arr.ndim > 3:
            arr = arr[0]

        if arr.ndim == 3 and arr.shape[0] <= 4 and arr.shape[-1] > 4:
            arr = np.moveaxis(arr, 0, -1)

        if arr.ndim == 3:
            if arr.shape[-1] == 1:
                arr = arr[..., 0]
            elif arr.shape[-1] == 2:
                zero = np.zeros_like(arr[..., :1])
                arr = np.concatenate([arr, zero], axis=-1)
            elif arr.shape[-1] > 3:
                arr = arr[..., :3]

        if arr.ndim not in (2, 3):
            return None
        return np.ascontiguousarray(arr)

    @classmethod
    def _load_raw_image_for_visualization(cls, image_path: Any) -> Optional[np.ndarray]:
        if image_path is None:
            return None
        path_str = str(image_path)
        if not path_str:
            return None

        path = Path(path_str)
        if not path.exists():
            logger.warning(f"可视化原图不存在: {path}")
            return None

        try:
            if path.suffix.lower() in {".tif", ".tiff"}:
                import tifffile

                image = tifffile.imread(str(path))
            else:
                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    logger.warning(f"cv2.imread 无法加载可视化原图: {path}")
                    return None
                if image.ndim == 3:
                    if image.shape[-1] == 4:
                        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
                    elif image.shape[-1] >= 3:
                        image = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2RGB)
            return cls._prepare_raw_image_for_visualization(image)
        except Exception as e:
            logger.warning(f"加载可视化原图失败 {path}: {e}")
            return None

    @staticmethod
    def _raw_image_matches_masks(
        raw_image: Optional[np.ndarray],
        gt_mask: Optional[np.ndarray],
        pred_mask: Optional[np.ndarray],
    ) -> bool:
        if raw_image is None:
            return False
        image_shape = raw_image.shape[:2]
        for mask in (gt_mask, pred_mask):
            if mask is None:
                continue
            mask_arr = np.asarray(mask).squeeze()
            if mask_arr.ndim < 2 or mask_arr.shape[-2:] != image_shape:
                return False
        return True

    @torch.no_grad()
    def _run_visualization_inference(
        self, split: str, max_images: int
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[Dict[str, Any]]]:
        loader = self._get_loader_by_split(split)
        if loader is None:
            return [], [], [], []

        dataset = getattr(loader, "dataset", None)
        indices = self._select_visualization_indices(dataset, max_images)
        if not indices:
            return [], [], [], []

        self.model.eval()
        images: List[np.ndarray] = []
        gt_masks: List[np.ndarray] = []
        pred_list: List[np.ndarray] = []
        frequency_records: List[Dict[str, Any]] = []

        chunk_size = int(getattr(loader, "batch_size", None) or 1)
        chunk_size = max(1, min(chunk_size, self.inference_visual_log_batch_size))
        for start in range(0, len(indices), chunk_size):
            chunk_indices = indices[start : start + chunk_size]
            samples = []
            kept_indices = []
            for i in chunk_indices:
                try:
                    samples.append(dataset[int(i)])
                    kept_indices.append(int(i))
                except Exception as e:
                    logger.warning(f"获取样本 {i} 失败: {e}")
            if not samples:
                continue

            try:
                batch = default_collate(samples)
            except Exception as e:
                logger.warning(f"组装 batch 失败: {e}")
                continue

            processed = self.prepare_data(batch)
            inputs = processed["input"]
            targets = processed["targets"]

            # 与 inference_dataset 完全一致：tiling / 级联，避免可视化和实际推理路径不一致。
            bs = inputs.shape[0]
            if self.ensemble_enabled and self.model1 is not None:
                pred_np = self._cascade_inference(inputs, bs)
            else:
                model_input = self._cellpose_model_input(inputs)
                pred_np = net_utils.run_net_tiled(
                    self.model,
                    model_input,
                    batch_size=bs,
                    augment=False,
                    tile_overlap=0.1,
                    bsize=self._model_tile_bsize(self.model),
                )

            # tiled / cascade 输出 [B, H, W, C]，postprocess 需要 [B, C, H, W]
            preds_raw = (
                torch.from_numpy(np.ascontiguousarray(pred_np))
                .permute(0, 3, 1, 2)
                .float()
            )
            if inputs.is_cuda:
                preds_raw = preds_raw.to(inputs.device, non_blocking=True)
            post = self.postprocess_predictions(preds_raw)
            pred_masks = post.get("pred_masks", None)
            image_paths = batch.get("image_path", [])
            gt_flow = targets.get("flow", None)

            n = min(bs, inputs.shape[0])
            for j in range(n):
                sample_path = self._get_sample_path(image_paths, j)

                gt = targets["mask"][j].detach().cpu().numpy()
                if gt.ndim == 3 and gt.shape[0] == 1:
                    gt = gt[0]

                if pred_masks is not None:
                    pm = pred_masks[j] if pred_masks.ndim == 3 else pred_masks
                    if pm.ndim == 3 and pm.shape[0] == 1:
                        pm = pm[0]
                else:
                    pm = None

                raw_img = self._load_raw_image_for_visualization(sample_path)
                if self._raw_image_matches_masks(raw_img, gt, pm):
                    img = raw_img
                else:
                    if raw_img is not None:
                        logger.warning(
                            "可视化原图尺寸与 mask 不一致，使用模型输入作为底图: "
                            f"{sample_path}"
                        )
                    img = inputs[j].detach().cpu().numpy()

                images.append(img)
                gt_masks.append(gt)
                pred_list.append(pm)

                if gt_flow is None or pred_np.shape[-1] < 2:
                    continue
                sample_name = (
                    Path(sample_path).stem
                    if sample_path is not None
                    else f"{split}_{kept_indices[j]}"
                )
                frequency_records.append(
                    {
                        "sample_index": kept_indices[j],
                        "sample_name": sample_name,
                        "image_path": str(sample_path) if sample_path is not None else "",
                        "gt_flow": gt_flow[j].detach().cpu().float().numpy()[:2],
                        "pred_flow": pred_np[j, :, :, :2].transpose(2, 0, 1).astype(np.float32),
                    }
                )

        return images, gt_masks, pred_list, frequency_records

    @staticmethod
    def _safe_float_array(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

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

    @staticmethod
    def _radial_power_spectrum(power: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        power = np.asarray(power, dtype=np.float64)
        h, w = power.shape
        yy, xx = np.indices((h, w))
        cy = (h - 1) / 2.0
        cx = (w - 1) / 2.0
        radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        radius_norm = radius / max(float(radius.max()), 1e-8)
        n_bins = max(16, min(128, int(max(h, w) // 2)))
        bin_idx = np.minimum((radius_norm * n_bins).astype(np.int32), n_bins - 1)
        sums = np.bincount(bin_idx.ravel(), weights=power.ravel(), minlength=n_bins)
        counts = np.bincount(bin_idx.ravel(), minlength=n_bins).clip(min=1)
        centers = (np.arange(n_bins, dtype=np.float32) + 0.5) / n_bins
        return centers, sums / counts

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
        flow = CellposePipelineV2._safe_float_array(flow)
        if flow.shape[-2] < 2 or flow.shape[-1] < 2:
            return np.zeros(flow.shape[-2:], dtype=np.float32)
        fy = flow[0]
        fx = flow[1]
        dfy_dy, dfy_dx = np.gradient(fy)
        dfx_dy, dfx_dx = np.gradient(fx)
        return np.sqrt(dfy_dy ** 2 + dfy_dx ** 2 + dfx_dy ** 2 + dfx_dx ** 2)

    def _flow_frequency_metrics(
        self, gt_flow: np.ndarray, pred_flow: np.ndarray
    ) -> Dict[str, float]:
        residual = pred_flow - gt_flow
        metrics: Dict[str, float] = {}
        for axis_name, axis_idx in (("y", 0), ("x", 1)):
            ratios = {}
            for name, flow in (
                ("gt", gt_flow),
                ("pred", pred_flow),
                ("residual", residual),
            ):
                ratio = self._high_freq_ratio(self._fft_power(flow[axis_idx]))
                ratios[name] = ratio
                metrics[f"hf_{name}_{axis_name}"] = ratio
            metrics[f"hf_delta_pred_minus_gt_{axis_name}"] = (
                ratios["pred"] - ratios["gt"]
            )
        return metrics

    def _plot_flow_frequency_diagnostics(self, record: Dict[str, Any]) -> "wandb.Image":
        gt_flow = 5.0 * self._safe_float_array(record["gt_flow"])
        pred_flow = self._safe_float_array(record["pred_flow"])
        residual = pred_flow - gt_flow

        metrics = self._flow_frequency_metrics(gt_flow, pred_flow)
        fig = plt.figure(figsize=(17, 18), constrained_layout=False)
        gs = fig.add_gridspec(4, 12, height_ratios=[1.0, 1.0, 1.15, 1.0])
        fig.suptitle(
            f"{record['sample_name']} | Flow frequency diagnostics | Residual = Pred - GT",
            fontsize=13,
            fontweight="bold",
        )

        rows = (("flow_y", 0, 0), ("flow_x", 1, 1))
        cols = (("GT", gt_flow), ("Pred", pred_flow), ("Residual", residual))
        for row_idx, (axis_name, axis_idx, _) in enumerate(rows):
            log_powers = [
                np.log1p(self._fft_power(flow[axis_idx]))
                for _, flow in cols
            ]
            joined = np.concatenate([p.ravel() for p in log_powers])
            vmin = float(np.percentile(joined, 1.0))
            vmax = float(np.percentile(joined, 99.5))
            for col_idx, ((name, _), log_power) in enumerate(zip(cols, log_powers)):
                ax = fig.add_subplot(gs[row_idx, col_idx * 4 : col_idx * 4 + 4])
                im = ax.imshow(log_power, cmap="turbo", vmin=vmin, vmax=vmax)
                ax.set_title(f"FFT power: {name} {axis_name}")
                ax.set_xticks([])
                ax.set_yticks([])
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

        radial_axes = (
            fig.add_subplot(gs[2, 0:6]),
            fig.add_subplot(gs[2, 6:12]),
        )
        for ax, (axis_name, axis_idx) in zip(radial_axes, (("flow_y", 0), ("flow_x", 1))):
            for label, flow in (
                ("GT", gt_flow),
                ("Pred", pred_flow),
                ("Residual", residual),
            ):
                centers, spectrum = self._radial_power_spectrum(
                    self._fft_power(flow[axis_idx])
                )
                ax.plot(centers, np.log1p(spectrum), linewidth=1.5, label=label)
            ax.axvline(
                self.flow_frequency_high_freq_cutoff,
                color="black",
                linestyle="--",
                linewidth=1.0,
                alpha=0.65,
                label="high-freq cutoff",
            )
            ax.set_title(
                f"Radial spectrum {axis_name} | "
                f"hf GT={metrics[f'hf_gt_{axis_name[-1]}']:.3f}, "
                f"Pred={metrics[f'hf_pred_{axis_name[-1]}']:.3f}, "
                f"Residual={metrics[f'hf_residual_{axis_name[-1]}']:.3f}"
            )
            ax.set_xlabel("normalized radial frequency")
            ax.set_ylabel("log1p(mean power)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        gt_grad = self._flow_gradient_magnitude(gt_flow)
        pred_grad = self._flow_gradient_magnitude(pred_flow)
        grad_error = np.abs(pred_grad - gt_grad)
        residual_grad = self._flow_gradient_magnitude(residual)

        panels = (
            ("GT |grad flow|", gt_grad),
            ("Pred |grad flow|", pred_grad),
            ("Abs grad error", grad_error),
            ("|grad residual flow|", residual_grad),
        )
        joined = np.concatenate([panel.ravel() for _, panel in panels])
        vmin = float(np.percentile(joined, 1.0))
        vmax = float(np.percentile(joined, 99.0))

        gradient_axes = [
            fig.add_subplot(gs[3, 0:3]),
            fig.add_subplot(gs[3, 3:6]),
            fig.add_subplot(gs[3, 6:9]),
            fig.add_subplot(gs[3, 9:12]),
        ]
        for ax, (title, panel) in zip(gradient_axes, panels):
            im = ax.imshow(panel, cmap="turbo", vmin=vmin, vmax=vmax)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

        caption = (
            f"{record['sample_name']} | "
            f"hf_y GT={metrics['hf_gt_y']:.4f}, Pred={metrics['hf_pred_y']:.4f}, "
            f"Residual={metrics['hf_residual_y']:.4f}, Delta={metrics['hf_delta_pred_minus_gt_y']:.4f}; "
            f"hf_x GT={metrics['hf_gt_x']:.4f}, Pred={metrics['hf_pred_x']:.4f}, "
            f"Residual={metrics['hf_residual_x']:.4f}, Delta={metrics['hf_delta_pred_minus_gt_x']:.4f}"
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
        img = wandb.Image(fig, caption=caption)
        plt.close(fig)
        return img

    def _log_flow_frequency_visualization(
        self, split: str, records: List[Dict[str, Any]]
    ):
        if not records or not self.flow_frequency_vis_enabled or not self._wandb_enabled():
            return
        if self.flow_frequency_max_images > 0:
            records = records[: self.flow_frequency_max_images]

        aggregate: Dict[str, List[float]] = {}
        diagnostic_images: List[wandb.Image] = []
        for record in records:
            gt_flow = 5.0 * self._safe_float_array(record["gt_flow"])
            pred_flow = self._safe_float_array(record["pred_flow"])
            metrics = self._flow_frequency_metrics(gt_flow, pred_flow)
            for key, value in metrics.items():
                aggregate.setdefault(key, []).append(value)
            diagnostic_images.append(self._plot_flow_frequency_diagnostics(record))

        payload: Dict[str, Any] = {}
        for chunk_idx, start in enumerate(
            range(0, len(diagnostic_images), self.inference_visual_log_batch_size)
        ):
            payload[f"{split}/flow_frequency/chunk_{chunk_idx:04d}"] = (
                diagnostic_images[start : start + self.inference_visual_log_batch_size]
            )
        for key, values in aggregate.items():
            payload[f"{split}/flow_frequency_summary/{key}"] = float(np.mean(values))
        payload[f"{split}/flow_frequency_summary/samples"] = len(records)
        payload[f"{split}/flow_frequency_summary/high_freq_cutoff"] = (
            self.flow_frequency_high_freq_cutoff
        )
        wandb.log(payload)

    @staticmethod
    def _chunk_triplets(
        images: List[np.ndarray],
        gts: List[np.ndarray],
        preds: List[np.ndarray],
        chunk_size: int,
    ):
        for start in range(0, len(images), chunk_size):
            end = start + chunk_size
            yield start // chunk_size, images[start:end], gts[start:end], preds[start:end]

    def _log_split_visualization(self, split: str, max_images: int, wandb_key: str):
        if not self.enable_visualization or not self._wandb_enabled():
            return
        if max_images <= 0:
            return
        try:
            images, gts, preds, frequency_records = self._run_visualization_inference(
                split, max_images
            )
            if not images:
                return
            for chunk_idx, img_chunk, gt_chunk, pred_chunk in self._chunk_triplets(
                images, gts, preds, self.inference_visual_log_batch_size
            ):
                vis = _generate_sample_visualizations_instance(
                    img_chunk, gt_chunk, pred_chunk,
                    split.capitalize(), len(img_chunk),
                    epoch=0, global_step=0,
                )
                if vis:
                    key = (
                        wandb_key
                        if len(images) <= self.inference_visual_log_batch_size
                        else f"{wandb_key}/chunk_{chunk_idx:04d}"
                    )
                    wandb.log({key: vis})

            self._log_flow_frequency_visualization(split, frequency_records)
        except Exception as e:
            logger.warning(f"[{split}] 可视化失败: {e}")

    # ================================================================== #
    #  WandB 分组上传（柱状图 + error bar）
    # ================================================================== #
    _METRIC_GROUPS = {
        "Detection": ["precision", "recall", "f1_score"],
        "Panoptic & AP": ["pq", "sq", "rq", "paper_ap"],
    }
    _METRIC_DISPLAY_NAMES = {
        "paper_ap": "ap",
    }

    def _log_inference_metrics_grouped(
        self,
        dataset_name: str,
        inference_metrics: Dict[str, float],
        log_data: Dict[str, Any],
    ):
        micro: Dict[str, float] = {}
        macro: Dict[str, List] = {}
        for k, v in inference_metrics.items():
            if k.endswith("_mean"):
                base = k[:-5]
                macro.setdefault(base, [None, None])
                macro[base][0] = v
            elif k.endswith("_std"):
                base = k[:-4]
                macro.setdefault(base, [None, None])
                macro[base][1] = v
            else:
                micro[k] = v

        for group_name, keys in self._METRIC_GROUPS.items():
            names = [k for k in keys if k in macro
                     and macro[k][0] is not None and macro[k][1] is not None]
            if not names:
                continue
            chart = self._plot_bar_chart(
                names, macro, f"{dataset_name.upper()} - {group_name}",
            )
            log_data[f"inference_{dataset_name}/{group_name}"] = chart

    @staticmethod
    def _plot_bar_chart(
        names: List[str],
        macro: Dict[str, List],
        title: str,
    ) -> "wandb.Image":
        means = [macro[k][0] for k in names]
        stds = [macro[k][1] for k in names]

        fig, ax = plt.subplots(figsize=(max(len(names) * 1.6, 5), 5))
        x = range(len(names))
        ax.bar(x, means, yerr=stds, capsize=5, alpha=0.75,
               color="steelblue", edgecolor="black", linewidth=1.0)
        for i, (m, s) in enumerate(zip(means, stds)):
            ax.text(i, m + s + 0.01, f"{m:.3f}±{s:.3f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_xticks(list(x))
        labels = [CellposePipelineV2._METRIC_DISPLAY_NAMES.get(k, k) for k in names]
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel("Value")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(bottom=0, top=max(m + s for m, s in zip(means, stds)) * 1.18)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        fig.tight_layout()

        img = wandb.Image(fig)
        plt.close(fig)
        return img

    # ================================================================== #
    #  推理 Callbacks（被 BasePipeline.run_inference 调用）
    # ================================================================== #
    def on_inference_start(self, dataset_name: str):
        if self.enable_wandb_logging and self.wandb_run is None:
            self._init_wandb(mode="inference")
        self.inference_start_time = time.time()
        self.logger.info(f"===== 开始推理 [{dataset_name}] =====")

    def on_inference_end(
        self, dataset_name: str, inference_metrics: Optional[Dict[str, float]] = None
    ):
        elapsed: Optional[float] = None
        if self.inference_start_time is not None:
            elapsed = time.time() - self.inference_start_time
            self.inference_times[dataset_name] = elapsed

        if inference_metrics:
            metrics_str = ", ".join(
                f"{k}={v:.4f}"
                for k, v in inference_metrics.items()
                if not (k.endswith("_mean") or k.endswith("_std"))
            )
            if metrics_str:
                self.logger.info(f"[{dataset_name}] 推理指标: {metrics_str}")

        if self._wandb_enabled():
            log_data: Dict[str, Any] = {}
            if elapsed is not None:
                log_data[f"timing/inference_{dataset_name}_time"] = elapsed
                log_data[f"timing/inference_{dataset_name}_time_minutes"] = elapsed / 60.0
            if inference_metrics:
                self._log_inference_metrics_grouped(dataset_name, inference_metrics, log_data)
            if log_data:
                try:
                    wandb.log(log_data)
                except Exception as e:
                    logger.warning(f"wandb 记录推理指标失败: {e}")

            if self.enable_visualization:
                max_n = {
                    "train": self.train_visual_images,
                    "val": self.val_visual_images,
                    "test": self.test_visual_images,
                }.get(dataset_name, 0)
                if max_n > 0:
                    self._log_split_visualization(
                        dataset_name, max_n, f"{dataset_name}/visualization"
                    )

    def on_inference_completion(self):
        if self._wandb_enabled() and self.inference_times:
            total = sum(self.inference_times.values())
            summary = {
                "timing/total_inference_time": total,
                "timing/total_inference_time_minutes": total / 60.0,
            }
            for k, v in self.inference_times.items():
                summary[f"timing/inference_{k}_time"] = v
                summary[f"timing/inference_{k}_time_minutes"] = v / 60.0
            try:
                wandb.summary.update(summary)
                self.logger.info(f"推理总时间: {total:.2f}s")
            except Exception as e:
                logger.warning(f"写入推理总结失败: {e}")
        self.finish()
