#!/usr/bin/env python3
"""Diagnose Cellpose flow endpoint dispersion on labeled CSV data.

Runs four postprocessing combinations:
  - GT flow + GT cellprob
  - Pred flow + GT cellprob
  - GT flow + Pred cellprob
  - Pred flow + Pred cellprob

The script also measures where GT-instance pixels land after following the
selected flow field, which directly tests whether each instance forms one
compact attractor basin.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataloader.csv_dataset import create_dataset
from src.models.cellpose import dynamics
from src.models.cellpose.model import CellposeModel
from src.utils import net_utils


LOGGER = logging.getLogger("endpoint_dispersion")


COMBOS = (
    ("gt_flow__gt_prob", "gt", "gt"),
    ("pred_flow__gt_prob", "pred", "gt"),
    ("gt_flow__pred_prob", "gt", "pred"),
    ("pred_flow__pred_prob", "pred", "pred"),
)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _checkpoint_path_from_config(config: Dict[str, Any]) -> Optional[str]:
    ckpt_cfg = config.get("checkpoint", {}).get("load_checkpoint", {})
    path = ckpt_cfg.get("path")
    return str(path) if path else None


def _strip_prefix_if_present(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if all(k.startswith(prefix) for k in state_dict):
        return {k[len(prefix) :]: v for k, v in state_dict.items()}
    return state_dict


def load_model(
    config: Dict[str, Any],
    checkpoint_path: Optional[Path],
    device: torch.device,
    pretrained_model: Optional[str] = None,
    net_type: Optional[str] = None,
) -> CellposeModel:
    model_cfg = copy.deepcopy(config.get("model", {}))
    model_cfg["device"] = str(device)
    if net_type is not None:
        model_cfg["net_type"] = net_type
    if pretrained_model is not None:
        model_cfg["pretrained_model"] = pretrained_model
        model = CellposeModel(model_cfg).to(device)
        LOGGER.info(
            "Loaded pretrained model via CellposeModel: %s (net_type=%s)",
            pretrained_model,
            model_cfg.get("net_type"),
        )
        model.eval()
        return model

    if checkpoint_path is None:
        raise ValueError("checkpoint_path is required when pretrained_model is not set")

    model_cfg["pretrained_model"] = None
    model = CellposeModel(model_cfg).to(device)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = _strip_prefix_if_present(state_dict, "module.")

    try:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
    except RuntimeError:
        # Some older checkpoints save only the inner net.
        net_state = _strip_prefix_if_present(state_dict, "net.")
        missing, unexpected = model.net.load_state_dict(net_state, strict=False)

    LOGGER.info(
        "Loaded checkpoint: %s | missing=%d unexpected=%d",
        checkpoint_path,
        len(missing),
        len(unexpected),
    )
    if missing:
        LOGGER.debug("Missing keys: %s", missing[:20])
    if unexpected:
        LOGGER.debug("Unexpected keys: %s", unexpected[:20])

    model.eval()
    return model


def make_dataset(config: Dict[str, Any], split: str):
    csv_cfg = config.get("csv", {})
    data_cfg = config.get("data", {})
    transform_cfg = copy.deepcopy(config.get("transform", {}))
    transform_cfg["target_size"] = None
    transform_cfg["enable_augmentation"] = False
    transform_cfg["preprocessing"] = copy.deepcopy(config.get("preprocessing", {}))

    label_type = csv_cfg.get("label_type", data_cfg.get("label_type", csv_cfg.get("mode", "mask")))
    target_key = csv_cfg.get(
        "target_key",
        data_cfg.get("target_key", "flow_path" if label_type in ("flow", "flow_labels") else "mask_path"),
    )
    data_root_value = csv_cfg.get("data_root", data_cfg.get("data_root", None))
    data_root = None if data_root_value in ("", None) else data_root_value

    return create_dataset(
        csv_path=csv_cfg.get("csv_path", data_cfg.get("csv_path")),
        split=split,
        data_root=data_root,
        image_key=csv_cfg.get("image_key", data_cfg.get("image_key", "image_path")),
        target_key=target_key,
        label_type=label_type,
        filter_config=csv_cfg.get("filter_config", data_cfg.get("filter_config", None)),
        weight_key=csv_cfg.get("weight_key", data_cfg.get("weight_key", "sample_weight")),
        transform_config=transform_cfg,
        is_training=False,
        seed=config.get("seed", None),
        repeat=1,
        enable_cache=False,
    )


def cellpose_model_input(image_bchw: torch.Tensor) -> np.ndarray:
    inputs_np = image_bchw.detach().cpu().contiguous().numpy()
    if inputs_np.shape[1] >= 3:
        model_input = inputs_np[:, :3]
    elif inputs_np.shape[1] == 2:
        third = inputs_np.mean(axis=1, keepdims=True)
        model_input = np.concatenate([inputs_np, third], axis=1)
    elif inputs_np.shape[1] == 1:
        model_input = np.repeat(inputs_np, 3, axis=1)
    else:
        raise ValueError(f"Input channel count should be >=1, got {inputs_np.shape[1]}")
    return model_input.astype(np.float32, copy=False)


def infer_prediction(
    model: torch.nn.Module,
    image_chw: torch.Tensor,
    tile_batch_size: int,
    tile_overlap: float,
    bsize: int,
) -> np.ndarray:
    model_input = cellpose_model_input(image_chw.unsqueeze(0))
    pred = net_utils.run_net_tiled(
        model,
        model_input,
        batch_size=tile_batch_size,
        augment=False,
        tile_overlap=tile_overlap,
        bsize=bsize,
    )
    if pred.ndim != 4 or pred.shape[0] != 1 or pred.shape[-1] < 3:
        raise RuntimeError(f"Unexpected prediction shape: {pred.shape}")
    return pred[0].astype(np.float32, copy=False)  # [H, W, 3]


def _to_label_and_flow(label: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    arr = label.detach().cpu().numpy()
    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"Expected label [3,H,W] or more, got {arr.shape}")
    instance = arr[0].astype(np.int32)
    flow = arr[1:3].astype(np.float32)
    return instance, flow


def compute_masks(
    dP_raw: np.ndarray,
    cellprob: np.ndarray,
    device: torch.device,
    niter: int,
    flow_threshold: Optional[float],
    cellprob_threshold: float,
    min_size: int,
    max_size_fraction: float,
) -> np.ndarray:
    return dynamics.resize_and_compute_masks(
        dP_raw.astype(np.float32, copy=False),
        cellprob.astype(np.float32, copy=False),
        niter=niter,
        cellprob_threshold=cellprob_threshold,
        flow_threshold=flow_threshold,
        do_3D=False,
        min_size=min_size,
        max_size_fraction=max_size_fraction,
        resize=None,
        device=device,
        method="Euler",
    )


def _positive_ids(mask: np.ndarray) -> np.ndarray:
    ids = np.unique(mask)
    return ids[ids > 0]


def instance_match_metrics(pred: np.ndarray, gt: np.ndarray, iou_threshold: float = 0.5) -> Dict[str, float]:
    pred = pred.astype(np.int64, copy=False)
    gt = gt.astype(np.int64, copy=False)
    p_ids = _positive_ids(pred)
    g_ids = _positive_ids(gt)
    n_p = int(len(p_ids))
    n_g = int(len(g_ids))

    if n_p == 0 or n_g == 0:
        tp = 0
        fp = n_p
        fn = n_g
        iou_sum = 0.0
    else:
        p_index = {int(pid): i for i, pid in enumerate(p_ids)}
        g_index = {int(gid): i for i, gid in enumerate(g_ids)}
        intersections: Dict[Tuple[int, int], int] = defaultdict(int)

        both = (pred > 0) & (gt > 0)
        for pid, gid in zip(pred[both].ravel(), gt[both].ravel()):
            intersections[(p_index[int(pid)], g_index[int(gid)])] += 1

        p_area = np.bincount(pred.ravel())
        g_area = np.bincount(gt.ravel())
        pairs = []
        for (pi, gi), inter in intersections.items():
            union = int(p_area[int(p_ids[pi])] + g_area[int(g_ids[gi])] - inter)
            iou = float(inter / union) if union > 0 else 0.0
            if iou >= iou_threshold:
                pairs.append((iou, pi, gi))
        pairs.sort(reverse=True)

        used_p = set()
        used_g = set()
        iou_sum = 0.0
        tp = 0
        for iou, pi, gi in pairs:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            iou_sum += iou
            tp += 1
        fp = n_p - tp
        fn = n_g - tp

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    jaccard_50 = tp / max(tp + fp + fn, 1)

    pred_fg = pred > 0
    gt_fg = gt > 0
    inter_fg = np.logical_and(pred_fg, gt_fg).sum()
    union_fg = np.logical_or(pred_fg, gt_fg).sum()
    binary_iou = float(inter_fg / union_fg) if union_fg > 0 else 0.0
    binary_dice = float(2 * inter_fg / max(pred_fg.sum() + gt_fg.sum(), 1))

    return {
        "n_pred": float(n_p),
        "n_gt": float(n_g),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "jaccard_50": float(jaccard_50),
        "mean_matched_iou": float(iou_sum / tp) if tp > 0 else 0.0,
        "binary_iou": binary_iou,
        "binary_dice": binary_dice,
    }


def _center_of_instance(mask: np.ndarray, instance_id: int) -> np.ndarray:
    y, x = np.nonzero(mask == instance_id)
    if len(y) == 0:
        return np.array([np.nan, np.nan], dtype=np.float32)
    ymean = int(np.round(float(y.mean())))
    xmean = int(np.round(float(x.mean())))
    inside = (y == ymean) & (x == xmean)
    if not inside.any():
        idx = np.argmin((y - ymean) ** 2 + (x - xmean) ** 2)
        ymean = int(y[idx])
        xmean = int(x[idx])
    return np.array([ymean, xmean], dtype=np.float32)


def endpoint_dispersion(
    dP_raw: np.ndarray,
    cellprob: np.ndarray,
    gt_instance: np.ndarray,
    device: torch.device,
    niter: int,
    cellprob_threshold: float,
    min_pixels: int = 10,
) -> Dict[str, float]:
    gt_instance = gt_instance.astype(np.int32, copy=False)
    prob_gate = cellprob > cellprob_threshold
    seed_mask = (gt_instance > 0) & prob_gate
    total_gt_fg = int((gt_instance > 0).sum())
    selected = int(seed_mask.sum())
    if selected == 0 or total_gt_fg == 0:
        return {
            "endpoint_instances": 0.0,
            "endpoint_selected_pixels": float(selected),
            "endpoint_gt_fg_pixels": float(total_gt_fg),
            "endpoint_coverage": 0.0,
        }

    inds = np.nonzero(seed_mask)
    flow_for_follow = dP_raw.astype(np.float32, copy=False) * prob_gate.astype(np.float32)[None, :, :] / 5.0
    p_final = dynamics.follow_flows(flow_for_follow, inds=inds, niter=niter, device=device, method="Euler")
    if torch.is_tensor(p_final):
        p_final = p_final.detach().cpu().numpy()
    p_final = np.asarray(p_final, dtype=np.float32)
    if p_final.shape[0] != 2:
        p_final = p_final.T

    labels = gt_instance[inds].astype(np.int32)
    stats: Dict[str, List[float]] = defaultdict(list)
    for instance_id in _positive_ids(gt_instance):
        inst_total = int((gt_instance == instance_id).sum())
        idx = np.nonzero(labels == instance_id)[0]
        if len(idx) < min_pixels:
            continue
        pts = p_final[:, idx]
        mean_pt = pts.mean(axis=1)
        radii = np.sqrt(np.sum((pts - mean_pt[:, None]) ** 2, axis=0))

        rounded = np.rint(pts).astype(np.int64)
        rounded[0] = np.clip(rounded[0], 0, gt_instance.shape[0] - 1)
        rounded[1] = np.clip(rounded[1], 0, gt_instance.shape[1] - 1)
        flat = rounded[0] * gt_instance.shape[1] + rounded[1]
        _, counts = np.unique(flat, return_counts=True)

        center = _center_of_instance(gt_instance, int(instance_id))
        center_offset = float(np.linalg.norm(mean_pt - center))

        stats["coverage"].append(float(len(idx) / max(inst_total, 1)))
        stats["selected_pixels"].append(float(len(idx)))
        stats["radius_mean"].append(float(np.mean(radii)))
        stats["radius_p50"].append(float(np.percentile(radii, 50)))
        stats["radius_p90"].append(float(np.percentile(radii, 90)))
        stats["radius_p95"].append(float(np.percentile(radii, 95)))
        stats["radius_max"].append(float(np.max(radii)))
        stats["max_bin_frac"].append(float(counts.max() / max(len(idx), 1)))
        stats["unique_bins"].append(float(len(counts)))
        stats["bins_ge_3"].append(float(np.sum(counts >= 3)))
        stats["bins_ge_10"].append(float(np.sum(counts >= 10)))
        stats["center_offset"].append(center_offset)

    out: Dict[str, float] = {
        "endpoint_instances": float(len(stats["coverage"])),
        "endpoint_selected_pixels": float(selected),
        "endpoint_gt_fg_pixels": float(total_gt_fg),
        "endpoint_coverage": float(selected / max(total_gt_fg, 1)),
    }
    for key, values in stats.items():
        arr = np.asarray(values, dtype=np.float32)
        if arr.size == 0:
            continue
        out[f"endpoint_{key}_mean"] = float(np.mean(arr))
        out[f"endpoint_{key}_median"] = float(np.median(arr))
        out[f"endpoint_{key}_p90"] = float(np.percentile(arr, 90))
    return out


def mean_dict(rows: Iterable[Dict[str, float]]) -> Dict[str, float]:
    buckets: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
                buckets[key].append(float(value))
    return {key: float(np.mean(values)) for key, values in sorted(buckets.items()) if values}


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _print_summary(summary: Dict[str, Dict[str, float]]) -> None:
    cols = [
        "jaccard_50",
        "f1",
        "precision",
        "recall",
        "mean_matched_iou",
        "binary_iou",
        "n_pred",
        "endpoint_coverage",
        "endpoint_radius_p90_mean",
        "endpoint_radius_p95_mean",
        "endpoint_max_bin_frac_mean",
        "endpoint_unique_bins_mean",
        "endpoint_center_offset_mean",
    ]
    print("\n=== Endpoint dispersion diagnostic summary ===")
    print("combo," + ",".join(cols))
    for combo, metrics in summary.items():
        vals = [f"{metrics.get(c, float('nan')):.4f}" for c in cols]
        print(combo + "," + ",".join(vals))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="src/models/cellpose/config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--pretrained-model",
        default=None,
        help="Load model through CellposeModel(pretrained_model=...). Overrides --checkpoint.",
    )
    parser.add_argument(
        "--net-type",
        default=None,
        help="Override config model.net_type, e.g. vit_sam or hiera_sam.",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all samples")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--tile-batch-size", type=int, default=8)
    parser.add_argument("--tile-overlap", type=float, default=0.1)
    parser.add_argument("--bsize", type=int, default=256)
    parser.add_argument("--output-dir", default="/tmp/cellpose_endpoint_dispersion")
    parser.add_argument("--device", default=None)
    parser.add_argument("--flow-threshold", type=float, default=None)
    parser.add_argument("--disable-flow-qc", action="store_true")
    parser.add_argument("--cellprob-threshold", type=float, default=None)
    parser.add_argument("--niter", type=int, default=None)
    parser.add_argument("--min-size", type=int, default=None)
    parser.add_argument("--max-size-fraction", type=float, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    _setup_logging(args.verbose)
    config = _load_yaml(Path(args.config))

    pretrained_model = args.pretrained_model or config.get("model", {}).get("pretrained_model")
    checkpoint = None if pretrained_model else (args.checkpoint or _checkpoint_path_from_config(config))
    if pretrained_model is None and checkpoint is None:
        raise ValueError("No checkpoint supplied and config checkpoint.load_checkpoint.path is empty")
    checkpoint_path = Path(checkpoint) if checkpoint is not None else None
    if checkpoint_path is not None and not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    if pretrained_model is not None and not Path(pretrained_model).exists():
        raise FileNotFoundError(pretrained_model)

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    pipeline_cfg = config.get("pipeline", {}).get("config", {})
    flow_threshold = (
        None
        if args.disable_flow_qc
        else (args.flow_threshold if args.flow_threshold is not None else float(pipeline_cfg.get("flow_threshold", 0.4)))
    )
    cellprob_threshold = (
        args.cellprob_threshold
        if args.cellprob_threshold is not None
        else float(pipeline_cfg.get("cellprob_threshold", 0.0))
    )
    niter = args.niter if args.niter is not None else int(pipeline_cfg.get("niter", 200))
    min_size = args.min_size if args.min_size is not None else int(pipeline_cfg.get("min_size", 15))
    max_size_fraction = (
        args.max_size_fraction
        if args.max_size_fraction is not None
        else float(pipeline_cfg.get("max_size_fraction", 0.4))
    )

    LOGGER.info("Device: %s", device)
    LOGGER.info(
        "Postprocess: flow_threshold=%s cellprob_threshold=%s niter=%s min_size=%s",
        flow_threshold,
        cellprob_threshold,
        niter,
        min_size,
    )

    dataset = make_dataset(config, args.split)
    total = len(dataset)
    if total == 0:
        raise RuntimeError(f"No samples found for split={args.split}")
    end = total if args.max_samples <= 0 else min(total, args.start_index + args.max_samples)
    indices = list(range(args.start_index, end))
    LOGGER.info("Dataset split=%s samples=%d selected=%d", args.split, total, len(indices))

    model = load_model(
        config,
        checkpoint_path,
        device,
        pretrained_model=pretrained_model,
        net_type=args.net_type,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_sample_rows: List[Dict[str, Any]] = []
    per_combo_metrics: Dict[str, List[Dict[str, float]]] = {name: [] for name, _, _ in COMBOS}
    t0 = time.time()

    for order, idx in enumerate(indices, start=1):
        sample = dataset[idx]
        image = sample["image"].float()
        gt_instance, gt_flow_unit = _to_label_and_flow(sample["label"])
        gt_cellprob = (gt_instance > 0).astype(np.float32)

        LOGGER.info(
            "[%d/%d] idx=%d image=%s shape=%s instances=%d",
            order,
            len(indices),
            idx,
            sample.get("image_path", ""),
            tuple(gt_instance.shape),
            int(gt_instance.max()),
        )

        pred = infer_prediction(
            model=model,
            image_chw=image,
            tile_batch_size=args.tile_batch_size,
            tile_overlap=args.tile_overlap,
            bsize=args.bsize,
        )
        pred_flow_raw = pred[:, :, :2].transpose(2, 0, 1).astype(np.float32)
        pred_cellprob = pred[:, :, 2].astype(np.float32)
        gt_flow_raw = 5.0 * gt_flow_unit.astype(np.float32)

        if pred_cellprob.shape != gt_cellprob.shape:
            raise RuntimeError(
                f"Prediction shape {pred_cellprob.shape} does not match GT {gt_cellprob.shape}"
            )

        flow_by_name = {"gt": gt_flow_raw, "pred": pred_flow_raw}
        prob_by_name = {"gt": gt_cellprob, "pred": pred_cellprob}

        for combo_name, flow_name, prob_name in COMBOS:
            dP = flow_by_name[flow_name]
            prob = prob_by_name[prob_name]
            masks = compute_masks(
                dP_raw=dP,
                cellprob=prob,
                device=device,
                niter=niter,
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,
                min_size=min_size,
                max_size_fraction=max_size_fraction,
            )
            metric = instance_match_metrics(masks, gt_instance, iou_threshold=0.5)
            endpoint = endpoint_dispersion(
                dP_raw=dP,
                cellprob=prob,
                gt_instance=gt_instance,
                device=device,
                niter=niter,
                cellprob_threshold=cellprob_threshold,
                min_pixels=max(3, min_size // 2),
            )
            row: Dict[str, Any] = {
                "sample_index": idx,
                "combo": combo_name,
                "image_path": sample.get("image_path", ""),
                "mask_path": sample.get("mask_path", ""),
                "label_path": sample.get("label_path", ""),
                "height": gt_instance.shape[0],
                "width": gt_instance.shape[1],
            }
            row.update(metric)
            row.update(endpoint)
            per_sample_rows.append(row)
            per_combo_metrics[combo_name].append({**metric, **endpoint})

        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {combo: mean_dict(rows) for combo, rows in per_combo_metrics.items()}
    metadata = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "pretrained_model": pretrained_model,
        "net_type_override": args.net_type,
        "split": args.split,
        "selected_samples": len(indices),
        "start_index": args.start_index,
        "flow_threshold": flow_threshold,
        "cellprob_threshold": cellprob_threshold,
        "niter": niter,
        "min_size": min_size,
        "max_size_fraction": max_size_fraction,
        "elapsed_seconds": time.time() - t0,
    }

    write_csv(output_dir / "per_sample_combo_metrics.csv", per_sample_rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "summary": summary}, f, indent=2, ensure_ascii=False)

    _print_summary(summary)
    print(f"\nWrote: {output_dir / 'summary.json'}")
    print(f"Wrote: {output_dir / 'per_sample_combo_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
