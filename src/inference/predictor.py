"""Synchronous 2-D inference (one input batch at a time) shared by CLI and training.

predict_image accepts raw HW/HWC arrays. predict_tensor accepts already normalized
BCHW tensors (the CSV loader contract). Tiling always uses the model input size.
"""
from pathlib import Path
from time import perf_counter
import copy
import json
import numpy as np
import torch
import tifffile
from ..dataloader.preprocessing import preprocess_image
from ..models.registry import ModelRegistry
from ..training.weight_loading import load_model_weights
from ..utils.net_utils import run_net_tiled
from ..utils.local_paths import io_path, plain_path


class Predictor:
    def __init__(self, model, config, auxiliary_model=None):
        from ..utils.config import resolve_config
        name = config.get("model", {}).get("name") or config.get("pipeline", {}).get("type") or "unet"
        config = resolve_config(name, config)
        self.model = model.eval()
        self.config = config
        self.task = config.get("pipeline", {}).get("type")
        if self.task not in {"cellpose", "unet"}:
            raise ValueError("pipeline.type must be cellpose or unet")
        self.settings = config.get("pipeline", {}).get("config", {})
        self.inference = config.get("inference", {})
        self.device = next(model.parameters()).device
        self.auxiliary_model = auxiliary_model
        if self.inference.get("ensemble", {}).get("enabled") and auxiliary_model is None:
            raise ValueError("Auxiliary inference requires an explicitly loaded auxiliary_model")
        if self.settings.get("do_3D", False) or self.settings.get("stitch_threshold", 0):
            raise ValueError("This inference entry supports independent 2-D images, not volume stitching")
        self.tile_batch_size = int(self.inference.get("tile_batch_size", 8))
        if self.tile_batch_size < 1:
            raise ValueError("tile_batch_size must be positive")

    @classmethod
    def from_checkpoint(cls, model_name, config, checkpoint, device=None):
        from ..utils.config import resolve_config, model_settings
        config = resolve_config(model_name, config, overrides={"device": device} if device else None, mode="predict")
        config = copy.deepcopy(config)
        model_config = model_settings(config)
        model_config["pretrained_model"] = None
        model_config["hiera_checkpoint"] = None
        model_config["device"] = config["device"]
        model = ModelRegistry.create_model(model_name, model_config).to(model_config["device"])
        from ..training.lora_utils import get_lora_config, apply_lora_to_model
        lora = get_lora_config(config.get("training", {}))
        if lora is not None:
            model = apply_lora_to_model(model, lora)
        source = torch.load(checkpoint, map_location="cpu", weights_only=False) if isinstance(checkpoint, (str, Path)) else checkpoint
        if isinstance(source, dict) and source.get("use_lora"):
            if not isinstance(checkpoint, (str, Path)):
                raise ValueError("LoRA checkpoints require a file path to resolve the adapter directory")
            from ..training.checkpoint_manager import CheckpointManager
            CheckpointManager({}, create_directory=False).load_checkpoint(checkpoint, model)
        else:
            load_model_weights(model, source, strict=True)
        return cls(model, config)

    def _tile(self, model, inputs):
        leaf = getattr(model, "_orig_mod", model)
        bsize = int(getattr(leaf, "bsize", self.settings.get("tile_bsize", 256)))
        return run_net_tiled(model, np.ascontiguousarray(inputs, dtype=np.float32),
            batch_size=self.tile_batch_size, augment=False,
            tile_overlap=float(self.inference.get("tile_overlap", 0.1)), bsize=bsize)

    def _unet_output(self, model, inputs):
        # Retain the original UNet context pad; tiling also handles small/odd images.
        pad = self.inference["context_pad"]
        if pad == 0:
            return self._tile(model, inputs)
        padded = np.pad(inputs, ((0,0), (0,0), (pad,pad), (pad,pad)), mode="reflect")
        output = self._tile(model, padded)
        return output[:, pad:-pad, pad:-pad, :]

    @torch.inference_mode()
    def predict_tensor(self, images):
        start = perf_counter()
        if isinstance(images, torch.Tensor):
            images = images.detach().cpu().float().numpy()
        images = np.asarray(images, dtype=np.float32)
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected normalized BCHW with 3 channels, got {images.shape}")
        if self.task == "unet":
            channels = int(self.config.get("model", {}).get("n_channels", 1))
            if channels not in (1, 3):
                raise ValueError("UNet supports 1 or 3 input channels")
            raw = np.maximum(self._unet_output(self.model, images[:, :channels]), 0)
            flat = raw.reshape(raw.shape[0], -1)
            lo, hi = np.quantile(flat, self.inference["output_quantiles"], axis=1)
            scale = np.where(hi-lo < 1e-6, 1.0, hi-lo)
            normalized = np.clip((raw-lo[:, None,None,None])/scale[:, None,None,None], 0, 1)
            result = {"prediction": (normalized * 255).astype(np.uint8), "raw": raw}
        else:
            if self.auxiliary_model is not None:
                aux = np.maximum(self._unet_output(self.auxiliary_model, images[:, :1]), 0)
                images = np.concatenate([images[:, :1], self.inference["auxiliary_scale"]*aux.transpose(0,3,1,2), np.zeros_like(images[:, :1])], axis=1)
            raw = self._tile(self.model, images)
            if raw.shape[-1] != 3:
                raise ValueError(f"Cellpose output must be [dy, dx, cellprob], got {raw.shape}")
            from ..models.cellpose import dynamics
            masks = []
            for output in raw:
                masks.append(dynamics.resize_and_compute_masks(output[..., :2].transpose(2,0,1), output[..., 2],
                    niter=self.settings.get("niter", 200),
                    cellprob_threshold=self.settings.get("cellprob_threshold", 0.0),
                    flow_threshold=self.settings.get("flow_threshold", 0.4),
                    min_size=self.settings.get("min_size", 15),
                    max_size_fraction=self.settings.get("max_size_fraction", 0.4),
                    device=self.device, method="Euler"))
            result = {"prediction": np.stack(masks), "cellprob": raw[..., 2], "raw": raw}
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        result["elapsed_seconds"] = perf_counter() - start
        return result

    def predict_image(self, image):
        preprocessing = self.config.get("preprocessing", self.config.get("transform", {}).get("preprocessing", {}))
        image = preprocess_image(image, preprocessing)
        return self.predict_tensor(image.transpose(2,0,1)[None])

    @staticmethod
    def save_prediction(prediction, path):
        path = io_path(path)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite prediction: {path}")
        array = np.asarray(prediction)
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        tifffile.imwrite(path, array)

    def predict_loader(self, loader, output_dir, *, stop_requested=None):
        """Finish each saved sample before observing a cooperative stop.

        The optional poller only observes requests. It never writes Worker ack
        files; the Pipeline applies cancellation after this report is durable.
        A forward/tiled batch is indivisible; no pause or CUDA interruption.
        """
        from ..evaluation.instance_metrics import InstanceMetrics
        from ..utils.atomic_files import atomic_bytes
        if stop_requested is not None and not callable(stop_requested):
            raise TypeError("stop_requested must be callable or None")
        output_dir = Path(output_dir)
        io_path(output_dir).mkdir(parents=True, exist_ok=True)
        evaluator = (InstanceMetrics({"metrics": self.config["evaluation"]})
                     if self.task == "cellpose" and self.inference["compute_metrics"] else None)
        samples, elapsed = 0, 0.0
        counts = {"success": 0, "failed": 0, "skipped": 0}
        seen = set()
        entries, stopped, iterator = [], False, None
        manifest_path = output_dir / "predictions_manifest.json"

        def poll():
            nonlocal stopped
            if not stopped and stop_requested is not None:
                stopped = bool(stop_requested())
            return stopped

        def manifest(status):
            if stop_requested is not None:
                atomic_bytes(manifest_path, json.dumps({"schema_version": 1, "status": status,
                    "samples": samples, "predictions_saved": sum(item["saved"] for item in entries),
                    "entries": entries}, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8"))

        try:
            manifest("running")
            if not poll():
                iterator = iter(loader)
            while iterator is not None and not poll():
                try:
                    batch = next(iterator)
                except StopIteration:
                    break
                if poll():
                    break
                paths = batch["image_path"]
                names = [Path(path).stem + ".tif" for path in paths]
                for name in names:
                    if name in seen:
                        raise ValueError(f"Duplicate output filename in input: {name}")
                    seen.add(name)
                result = self.predict_tensor(batch["image"])
                elapsed += result["elapsed_seconds"]
                for i, name in enumerate(names):
                    if poll():
                        break
                    saved = bool(self.inference.get("save_results", True))
                    if saved:
                        self.save_prediction(result["prediction"][i], output_dir/name)
                    if stop_requested is not None:
                        entries.append({"index": samples, "source": str(paths[i]),
                                        "path": name if saved else None, "saved": saved})
                        manifest("running")  # Preserve completed files even if metric evaluation fails.
                    if evaluator is not None and batch.get("mask_path") is not None:
                        status = evaluator.update_inference_metric_sample(result["prediction"][i], batch["mask_path"][i], result["cellprob"][i], samples)
                        counts[status] += 1
                    samples += 1
                if stopped:
                    break
            poll()  # Linearization point before declaring this loader complete.
            metrics = evaluator.compute() if evaluator is not None and evaluator.num_images_used else {}
            report = {**metrics, "samples": samples, "inference_seconds": elapsed,
                      **{f"metric_{k}": v for k, v in counts.items()}}
            if stop_requested is not None:
                report["prediction_manifest"] = str(plain_path(manifest_path))
            if stopped:
                report["outcome"] = "cancelled"
            atomic_bytes(output_dir / "metrics.json", json.dumps(report, indent=2).encode("utf-8"))
            manifest("cancelled" if stopped else "completed")
            return report
        except BaseException as error:
            try:
                manifest("failed")
            except BaseException as manifest_error:
                error.add_note(f"Partial prediction manifest failed: {manifest_error}")
            raise
        finally:
            from ..training.execution_hooks import close_iterator
            import sys
            original_error = sys.exc_info()[1]
            try:
                close_iterator(iterator)
            except BaseException as cleanup_error:
                if original_error is None:
                    manifest("failed")
                    raise
                original_error.add_note(f"Prediction iterator cleanup failed: {cleanup_error}")
