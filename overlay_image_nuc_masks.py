import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from skimage.segmentation import find_boundaries
from tqdm import tqdm


# Fill these paths and run this file directly, or pass them from the command line.
CONFIG = {
    "csv": r"/home/wsy_cellspace/data/gt_0.csv",
    "image": r"",
    "nuc": r"",
    "pred_mask": r"",
    "gt_mask": r"",
    "output_dir": r"",
    "metrics_csv": "metrics.csv",
    "image_column": "image_path",
    "nuc_column": "nuc_channel_path",
    "gt_mask_column": "mask_path",
    "pred_columns": "cellpose_pred_path,dino_pred_path",
    "pred_dir_name": "cellpose-pred",
    "pred_overlay_dir_name": "",
    "base_pred_dir_name": "",
    "max_samples": 0,
    "save_gt_overlay": True,
    "compute_metrics": True,
    "include_cell_type": "",
    "include_path_contains": "",
    "iou_threshold": 0.5,
    "min_instance_size": 0,
    "view_mode": "overlay",
    "phase_autoscale_scope": "image",
    "phase_autoscale_max_images": 512,
    "phase_autoscale_pixel_stride": 8,
    "phase_low_percentile": 1.0,
    "phase_high_percentile": 99.0,
    "phase_gamma": 1.0,
    "phase_contrast": 1.0,
    "phase_brightness": 0.0,
    "phase_clahe": False,
    "phase_method": "percentile",
    "phase_bg_sigma": 30.0,
    "label_panels": True,
    "panel_separator": 6,
    "mask_mode": "outline",
    "mask_color": "green",
    "mask_alpha": 0.35,
    "outline_alpha": 1.0,
    "outline_width": 2,
    "phase_alpha": 1.0,
    "nuc_alpha": 0.25,
    "nuc_low_percentile": 5.0,
    "nuc_high_percentile": 99.9,
    "nuc_gamma": 0.8,
}

VALID_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
METRIC_FIELDS = [
    "model",
    "pred_column",
    "file",
    "image_path",
    "nuc_path",
    "pred_mask_path",
    "gt_mask_path",
    "pred_overlay_path",
    "gt_overlay_path",
    "Px_TP(%)",
    "Px_FP(%)",
    "Px_FN(%)",
    "Px_IoU",
    "Px_Dice",
    "Px_Acc",
    "Pred_Count",
    "GT_Count",
    "Inst_TP",
    "Inst_FP",
    "Inst_FN",
    "Inst_Precision",
    "Inst_Recall",
    "Inst_F1",
    "Inst_PQ",
    "Inst_SQ",
    "Inst_RQ",
    "metric_error",
]


class SegmentationEvaluator:
    def __init__(self, iou_threshold=0.5, min_instance_size=0):
        self.iou_threshold = iou_threshold
        self.min_instance_size = min_instance_size
        self.eps = 1e-8

    def compute_metrics(self, gt_mask, pred_mask):
        gt_mask, pred_mask = prepare_metric_masks(gt_mask, pred_mask)
        pixel_metrics = self.compute_pixel_metrics(gt_mask, pred_mask)
        instance_metrics = self.compute_instance_metrics(gt_mask, pred_mask)
        return {**pixel_metrics, **instance_metrics}

    def compute_pixel_metrics(self, gt_mask, pred_mask):
        gt_binary = gt_mask > 0
        pred_binary = pred_mask > 0
        total_pixels = gt_mask.size

        tp = np.count_nonzero(gt_binary & pred_binary)
        fp = np.count_nonzero((~gt_binary) & pred_binary)
        fn = np.count_nonzero(gt_binary & (~pred_binary))
        tn = total_pixels - tp - fp - fn

        iou = tp / (tp + fp + fn + self.eps)
        dice = 2 * tp / (2 * tp + fp + fn + self.eps)
        acc = (tp + tn) / (total_pixels + self.eps)

        return {
            "Px_TP(%)": round(tp / total_pixels * 100, 4),
            "Px_FP(%)": round(fp / total_pixels * 100, 4),
            "Px_FN(%)": round(fn / total_pixels * 100, 4),
            "Px_IoU": round(iou * 100, 4),
            "Px_Dice": round(dice * 100, 4),
            "Px_Acc": round(acc * 100, 4),
        }

    def compute_instance_metrics(self, gt_mask, pred_mask):
        gt_mask = normalize_instance_mask(gt_mask, self.min_instance_size)
        pred_mask = normalize_instance_mask(pred_mask, self.min_instance_size)

        gt_ids = np.unique(gt_mask)
        pred_ids = np.unique(pred_mask)
        gt_ids = gt_ids[gt_ids != 0]
        pred_ids = pred_ids[pred_ids != 0]

        gt_count = len(gt_ids)
        pred_count = len(pred_ids)

        metrics = {
            "Pred_Count": pred_count,
            "GT_Count": gt_count,
            "Inst_TP": 0,
            "Inst_FP": pred_count,
            "Inst_FN": gt_count,
            "Inst_Precision": 0.0,
            "Inst_Recall": 0.0,
            "Inst_F1": 0.0,
            "Inst_PQ": 0.0,
            "Inst_SQ": 0.0,
            "Inst_RQ": 0.0,
        }

        if gt_count == 0 and pred_count == 0:
            metrics.update(
                {
                    "Inst_FP": 0,
                    "Inst_FN": 0,
                    "Inst_Precision": 100.0,
                    "Inst_Recall": 100.0,
                    "Inst_F1": 100.0,
                    "Inst_PQ": 100.0,
                    "Inst_SQ": 100.0,
                    "Inst_RQ": 100.0,
                }
            )
            return metrics

        if gt_count == 0 or pred_count == 0:
            return metrics

        iou_matrix = compute_iou_matrix(pred_mask, gt_mask, pred_ids, gt_ids)
        tp_count, matched_iou_sum = match_instances_greedy(iou_matrix, self.iou_threshold)

        fp_count = pred_count - tp_count
        fn_count = gt_count - tp_count
        precision = tp_count / (tp_count + fp_count + self.eps)
        recall = tp_count / (tp_count + fn_count + self.eps)
        f1 = 2 * precision * recall / (precision + recall + self.eps)
        sq = matched_iou_sum / (tp_count + self.eps) if tp_count > 0 else 0.0
        rq = f1
        pq = sq * rq

        metrics.update(
            {
                "Inst_TP": int(tp_count),
                "Inst_FP": int(fp_count),
                "Inst_FN": int(fn_count),
                "Inst_Precision": round(precision * 100, 4),
                "Inst_Recall": round(recall * 100, 4),
                "Inst_F1": round(f1 * 100, 4),
                "Inst_PQ": round(pq * 100, 4),
                "Inst_SQ": round(sq * 100, 4),
                "Inst_RQ": round(rq * 100, 4),
            }
        )
        return metrics


def read_image(path, flags=cv2.IMREAD_UNCHANGED):
    path = str(path)
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, buffer = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Failed to encode output image: {path}")
    buffer.tofile(str(path))


def robust_normalize(img, low_p=1.0, high_p=99.0, gamma=1.0):
    if img is None:
        return None

    img = img.astype(np.float32)
    low = np.percentile(img, low_p)
    high = np.percentile(img, high_p)
    norm = np.clip(img, low, high)
    norm = (norm - low) / (high - low + 1e-8)

    if gamma != 1.0:
        norm = np.power(norm, gamma)

    return (norm * 255).astype(np.uint8)


COLOR_MAP_BGR = {
    "green": (0, 255, 0),
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "yellow": (0, 255, 255),
    "cyan": (255, 255, 0),
    "magenta": (255, 0, 255),
    "orange": (0, 165, 255),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
}


def parse_bgr_color(value):
    if value is None:
        return COLOR_MAP_BGR["green"]

    if isinstance(value, str):
        text = value.strip().lower()
        if text in COLOR_MAP_BGR:
            return COLOR_MAP_BGR[text]

        parts = [part.strip() for part in text.replace(";", ",").split(",")]
        if len(parts) == 3:
            try:
                return tuple(int(np.clip(float(part), 0, 255)) for part in parts)
            except ValueError as exc:
                raise ValueError(f"Invalid BGR color value: {value}") from exc

        raise ValueError(
            f"Invalid color '{value}'. Use a name like green/yellow or B,G,R values."
        )

    if isinstance(value, (tuple, list, np.ndarray)) and len(value) == 3:
        return tuple(int(np.clip(float(part), 0, 255)) for part in value)

    raise ValueError(f"Invalid color value: {value}")


def to_gray(img):
    if img is None:
        return None
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        return img[:, :, 0]
    raise ValueError(f"Unsupported image dimensions: {img.shape}")


def prepare_metric_masks(gt_mask, pred_mask):
    gt_mask = to_gray(gt_mask)
    pred_mask = to_gray(pred_mask)
    pred_mask = resize_like(pred_mask, gt_mask.shape, cv2.INTER_NEAREST)

    gt_mask = np.nan_to_num(gt_mask).astype(np.int64, copy=False)
    pred_mask = np.nan_to_num(pred_mask).astype(np.int64, copy=False)
    gt_mask[gt_mask < 0] = 0
    pred_mask[pred_mask < 0] = 0
    return gt_mask, pred_mask


def normalize_instance_mask(mask, min_instance_size=0):
    mask = np.asarray(mask)
    positive_ids = np.unique(mask)
    positive_ids = positive_ids[positive_ids != 0]

    if len(positive_ids) == 0:
        return np.zeros(mask.shape, dtype=np.int32)

    if len(positive_ids) == 1:
        _, compact = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)
        compact = compact.astype(np.int32)
    else:
        ids, inverse = np.unique(mask, return_inverse=True)
        mapping = np.zeros(len(ids), dtype=np.int32)
        mapping[ids != 0] = np.arange(1, np.count_nonzero(ids != 0) + 1)
        compact = mapping[inverse].reshape(mask.shape)

    if min_instance_size > 0:
        ids, counts = np.unique(compact, return_counts=True)
        small_ids = ids[(ids != 0) & (counts < min_instance_size)]
        if len(small_ids) > 0:
            compact[np.isin(compact, small_ids)] = 0
            compact = normalize_instance_mask(compact, min_instance_size=0)

    return compact


def compute_iou_matrix(pred_mask, gt_mask, pred_ids, gt_ids):
    matrix = np.zeros((len(pred_ids), len(gt_ids)), dtype=np.float32)
    overlap = (pred_mask > 0) & (gt_mask > 0)
    if not np.any(overlap):
        return matrix

    pred_index = {inst_id: idx for idx, inst_id in enumerate(pred_ids)}
    gt_index = {inst_id: idx for idx, inst_id in enumerate(gt_ids)}
    pred_areas = np.bincount(pred_mask.ravel())
    gt_areas = np.bincount(gt_mask.ravel())

    scale = int(gt_ids.max()) + 1
    pair_codes = pred_mask[overlap].astype(np.int64) * scale + gt_mask[overlap].astype(np.int64)
    unique_pairs, intersections = np.unique(pair_codes, return_counts=True)

    for pair_code, intersection in zip(unique_pairs, intersections):
        pred_id, gt_id = divmod(int(pair_code), scale)
        pred_pos = pred_index.get(pred_id)
        gt_pos = gt_index.get(gt_id)
        if pred_pos is None or gt_pos is None:
            continue

        union = pred_areas[pred_id] + gt_areas[gt_id] - intersection
        matrix[pred_pos, gt_pos] = intersection / union

    return matrix


def match_instances_greedy(iou_matrix, iou_threshold):
    pred_indices, gt_indices = np.where(iou_matrix >= iou_threshold)
    iou_values = iou_matrix[pred_indices, gt_indices]
    order = np.argsort(iou_values)[::-1]

    matched_pred = set()
    matched_gt = set()
    tp_count = 0
    matched_iou_sum = 0.0

    for idx in order:
        pred_idx = int(pred_indices[idx])
        gt_idx = int(gt_indices[idx])
        if pred_idx in matched_pred or gt_idx in matched_gt:
            continue

        matched_pred.add(pred_idx)
        matched_gt.add(gt_idx)
        tp_count += 1
        matched_iou_sum += float(iou_values[idx])

    return tp_count, matched_iou_sum


def normalize_to_unit(img, low_p=1.0, high_p=99.0, gamma=1.0, vmin=None, vmax=None):
    arr = np.asarray(img, dtype=np.float32)
    valid = np.isfinite(arr)
    if not valid.any():
        return np.zeros(arr.shape, dtype=np.float32)

    low = float(vmin) if vmin is not None else np.percentile(arr[valid], low_p)
    high = float(vmax) if vmax is not None else np.percentile(arr[valid], high_p)
    if high - low < 1e-8:
        return np.zeros(arr.shape, dtype=np.float32)

    norm = np.clip((arr - low) / (high - low), 0.0, 1.0)
    if gamma > 0 and gamma != 1.0:
        norm = np.power(norm, gamma)
    return norm.astype(np.float32)


def apply_brightness_contrast(norm, contrast=1.0, brightness=0.0):
    norm = np.asarray(norm, dtype=np.float32)
    norm = (norm - 0.5) * contrast + 0.5 + brightness
    return np.clip(norm, 0.0, 1.0)


def display_channel_uint8(
    channel,
    low_p=1.0,
    high_p=99.0,
    gamma=1.0,
    contrast=1.0,
    brightness=0.0,
    use_clahe=False,
    vmin=None,
    vmax=None,
):
    norm = normalize_to_unit(
        channel,
        low_p=low_p,
        high_p=high_p,
        gamma=gamma,
        vmin=vmin,
        vmax=vmax,
    )

    if use_clahe:
        norm_u8 = (norm * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        norm = clahe.apply(norm_u8).astype(np.float32) / 255.0

    norm = apply_brightness_contrast(norm, contrast=contrast, brightness=brightness)
    return (norm * 255).astype(np.uint8)


def flatten_phase_background(channel, sigma=30.0):
    channel = np.asarray(channel, dtype=np.float32)
    bg = cv2.GaussianBlur(channel, (0, 0), float(sigma))
    return channel - bg + float(np.median(bg))


def normalize_base_image(
    img,
    phase_low_percentile=1.0,
    phase_high_percentile=99.0,
    phase_gamma=0.9,
    phase_contrast=1.15,
    phase_brightness=0.0,
    phase_clahe=False,
    phase_method="percentile",
    phase_bg_sigma=30.0,
    phase_display_min=None,
    phase_display_max=None,
):
    phase_method = str(phase_method).strip().lower()

    if img.ndim == 2:
        channel = img
        if phase_method in {"bg-flat", "background-flat", "background-flatten", "flatten"}:
            channel = flatten_phase_background(channel, sigma=phase_bg_sigma)
        gray = display_channel_uint8(
            channel,
            low_p=phase_low_percentile,
            high_p=phase_high_percentile,
            gamma=phase_gamma,
            contrast=phase_contrast,
            brightness=phase_brightness,
            use_clahe=phase_clahe,
            vmin=phase_display_min,
            vmax=phase_display_max,
        )
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if img.ndim == 3:
        if img.shape[2] > 3:
            img = img[:, :, :3]
        channels = [
            display_channel_uint8(
                flatten_phase_background(img[:, :, ch], sigma=phase_bg_sigma)
                if phase_method
                in {"bg-flat", "background-flat", "background-flatten", "flatten"}
                else img[:, :, ch],
                low_p=phase_low_percentile,
                high_p=phase_high_percentile,
                gamma=phase_gamma,
                contrast=phase_contrast,
                brightness=phase_brightness,
                use_clahe=phase_clahe,
                vmin=phase_display_min,
                vmax=phase_display_max,
            )
            for ch in range(img.shape[2])
        ]
        if len(channels) == 1:
            return cv2.cvtColor(channels[0], cv2.COLOR_GRAY2BGR)
        if len(channels) == 2:
            channels.append(np.zeros_like(channels[0]))
        return cv2.merge(channels[:3])

    raise ValueError(f"Unsupported image dimensions: {img.shape}")


def resize_like(src, target_shape, interpolation):
    target_h, target_w = target_shape[:2]
    if src.shape[:2] == (target_h, target_w):
        return src
    return cv2.resize(src, (target_w, target_h), interpolation=interpolation)


def thicken_boundary(boundaries, width):
    width = int(max(1, round(width)))
    if width <= 1:
        return boundaries

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    return cv2.dilate(boundaries.astype(np.uint8), kernel, iterations=1) > 0


def instance_boundaries(label_mask):
    labels = np.nan_to_num(label_mask).astype(np.int64, copy=False)
    labels[labels < 0] = 0
    return find_boundaries(labels, mode="inner", background=0)


def overlay_mask_display(
    overlay,
    mask,
    mask_mode,
    mask_color,
    mask_alpha,
    outline_width,
    outline_alpha=1.0,
):
    mask_mode = str(mask_mode).strip().lower()
    if mask_mode in {"none", "off", "false", "0"}:
        return overlay

    mask_alpha = float(np.clip(mask_alpha, 0.0, 1.0))
    outline_alpha = float(np.clip(outline_alpha, 0.0, 1.0))
    mask_fg = mask > 0
    boundaries = instance_boundaries(mask)
    boundaries = thicken_boundary(boundaries, outline_width)

    color = np.array(mask_color, dtype=np.float32)
    out = overlay.copy()

    if mask_mode == "blend":
        out[mask_fg] = (
            (1.0 - mask_alpha) * out[mask_fg].astype(np.float32) + mask_alpha * color
        ).astype(np.uint8)
    elif mask_mode == "overlay":
        out[mask_fg] = color.astype(np.uint8)
    elif mask_mode != "outline":
        raise ValueError("mask_mode must be one of: outline, blend, overlay, none")

    out[boundaries] = (
        (1.0 - outline_alpha) * out[boundaries].astype(np.float32)
        + outline_alpha * color
    ).astype(np.uint8)
    return out


def add_panel_label(panel, label):
    if not label:
        return panel

    bar_h = 28
    out = np.zeros((panel.shape[0] + bar_h, panel.shape[1], 3), dtype=np.uint8)
    out[bar_h:] = panel
    cv2.putText(
        out,
        str(label),
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return out


def make_layer_view(phase_panel, nuc_panel, pred_panel, label_panels=True, panel_separator=6):
    panels = [phase_panel, nuc_panel, pred_panel]
    labels = ["Phase", "Phase + Nuc", "Phase + Nuc + Pred"]
    if label_panels:
        panels = [add_panel_label(panel, label) for panel, label in zip(panels, labels)]

    height = max(panel.shape[0] for panel in panels)
    padded = []
    for panel in panels:
        if panel.shape[0] < height:
            pad = np.zeros((height - panel.shape[0], panel.shape[1], 3), dtype=np.uint8)
            panel = np.concatenate([panel, pad], axis=0)
        padded.append(panel)

    sep_w = int(max(0, panel_separator))
    if sep_w <= 0:
        return np.concatenate(padded, axis=1)

    separator = np.full((height, sep_w, 3), 28, dtype=np.uint8)
    out = padded[0]
    for panel in padded[1:]:
        out = np.concatenate([out, separator, panel], axis=1)
    return out


def overlay_nuc_channel(
    base,
    nuc,
    phase_alpha=1.0,
    nuc_alpha=0.25,
    nuc_low_percentile=5.0,
    nuc_high_percentile=99.9,
    nuc_gamma=0.8,
):
    nuc_gray = resize_like(to_gray(nuc), base.shape, cv2.INTER_LINEAR)
    phase_alpha = float(np.clip(phase_alpha, 0.0, 1.0))
    nuc_alpha = float(np.clip(nuc_alpha, 0.0, 1.0))
    nuc_8bit = display_channel_uint8(
        nuc_gray,
        low_p=nuc_low_percentile,
        high_p=nuc_high_percentile,
        gamma=nuc_gamma,
        contrast=1.0,
        brightness=0.0,
        use_clahe=False,
    )
    zeros = np.zeros_like(nuc_8bit)
    nuc_red = cv2.merge([zeros, zeros, nuc_8bit])
    return cv2.addWeighted(base, phase_alpha, nuc_red, nuc_alpha, 0)


def overlay_image_nuc_mask(
    image,
    nuc,
    mask,
    mask_color=(0, 255, 0),
    mask_mode="outline",
    mask_alpha=0.35,
    outline_alpha=1.0,
    outline_width=2,
    phase_alpha=1.0,
    nuc_alpha=0.35,
    phase_low_percentile=1.0,
    phase_high_percentile=99.0,
    phase_gamma=0.9,
    phase_contrast=1.15,
    phase_brightness=0.0,
    phase_clahe=False,
    phase_method="percentile",
    phase_bg_sigma=30.0,
    phase_display_min=None,
    phase_display_max=None,
    nuc_low_percentile=5.0,
    nuc_high_percentile=99.9,
    nuc_gamma=0.8,
    view_mode="overlay",
    label_panels=True,
    panel_separator=6,
):
    base = normalize_base_image(
        image,
        phase_low_percentile=phase_low_percentile,
        phase_high_percentile=phase_high_percentile,
        phase_gamma=phase_gamma,
        phase_contrast=phase_contrast,
        phase_brightness=phase_brightness,
        phase_clahe=phase_clahe,
        phase_method=phase_method,
        phase_bg_sigma=phase_bg_sigma,
        phase_display_min=phase_display_min,
        phase_display_max=phase_display_max,
    )

    nuc_overlay = overlay_nuc_channel(
        base,
        nuc,
        phase_alpha=phase_alpha,
        nuc_alpha=nuc_alpha,
        nuc_low_percentile=nuc_low_percentile,
        nuc_high_percentile=nuc_high_percentile,
        nuc_gamma=nuc_gamma,
    )

    mask_gray = resize_like(to_gray(mask), base.shape, cv2.INTER_NEAREST)
    pred_overlay = overlay_mask_display(
        nuc_overlay,
        mask_gray,
        mask_mode=mask_mode,
        mask_color=parse_bgr_color(mask_color),
        mask_alpha=float(mask_alpha),
        outline_width=outline_width,
        outline_alpha=outline_alpha,
    )

    if str(view_mode).strip().lower() in {"layers", "layer", "panel", "panels"}:
        return make_layer_view(
            base,
            nuc_overlay,
            pred_overlay,
            label_panels=label_panels,
            panel_separator=panel_separator,
        )

    return pred_overlay


def list_files(path):
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in VALID_EXTS)


def resolve_csv_path(path_value, csv_dir):
    if path_value is None:
        return None

    path_value = str(path_value).strip()
    if not path_value:
        return None

    path = Path(path_value)
    if not path.is_absolute():
        path = csv_dir / path
    return path


def safe_output_stem(stem):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in stem)


def csv_output_stem(image_path, row_number):
    return f"{row_number:06d}_{safe_output_stem(image_path.stem)}"


def parse_csv_list(value):
    if not value:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def model_name_from_pred_column(column):
    name = column
    for suffix in ("_mask_path", "_path"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return safe_output_stem(name)


def model_name_from_pred_dir(pred_dir_name):
    return safe_output_stem(str(pred_dir_name).replace("-", "_"))


def model_overlay_dir(model_name, view_mode="overlay"):
    suffix = "layer_view" if str(view_mode).strip().lower() in {"layers", "layer", "panel", "panels"} else "overlay"
    return f"{safe_output_stem(model_name)}_{suffix}" if model_name else f"pred_{suffix}"


def model_overlay_dir_for_index(args, model_name, index):
    overlay_dir_names = parse_csv_list(getattr(args, "pred_overlay_dir_name", ""))
    if overlay_dir_names:
        if len(overlay_dir_names) == 1:
            return overlay_dir_names[0]
        if index < len(overlay_dir_names):
            return overlay_dir_names[index]
    return model_overlay_dir(model_name, args.view_mode)


def metrics_csv_for_group(metrics_csv_name, output_dir, model_name=""):
    csv_path = Path(metrics_csv_name)
    if model_name:
        suffix = csv_path.suffix or ".csv"
        csv_path = csv_path.with_name(f"{csv_path.stem}_{safe_output_stem(model_name)}{suffix}")
    if not csv_path.is_absolute():
        csv_path = Path(output_dir) / csv_path
    return csv_path


def collect_missing_paths(named_paths):
    missing = []
    for name, path in named_paths:
        if path is None or not Path(path).exists():
            missing.append(name)
    return missing


def row_matches_filters(csv_row, args):
    if args.include_cell_type:
        if str(csv_row.get("cell_type", "")) != str(args.include_cell_type):
            return False

    if args.include_path_contains:
        if args.include_path_contains not in str(csv_row.get(args.image_column, "")):
            return False

    return True


def sampled_rows(rows, max_rows):
    if max_rows <= 0 or len(rows) <= max_rows:
        return rows

    indices = np.linspace(0, len(rows) - 1, max_rows).round().astype(int)
    return [rows[int(i)] for i in np.unique(indices)]


def compute_phase_display_ranges(rows, csv_dir, args):
    scope = str(args.phase_autoscale_scope).strip().lower()
    if scope == "image":
        return {}

    grouped = {}
    for row in rows:
        image_path = resolve_csv_path(row.get(args.image_column), csv_dir)
        if image_path is None or not image_path.exists():
            continue

        if scope in {"csv-root", "root", "vessel"}:
            key = str(image_path.parent.parent)
        elif scope in {"csv-all", "all"}:
            key = "__all__"
        else:
            raise ValueError("phase_autoscale_scope must be one of: image, csv-root, csv-all")
        grouped.setdefault(key, []).append(row)

    ranges = {}
    for key, group_rows in grouped.items():
        values = []
        for row in tqdm(
            sampled_rows(group_rows, args.phase_autoscale_max_images),
            desc=f"Autoscale phase {Path(key).name if key != '__all__' else 'all'}",
        ):
            image_path = resolve_csv_path(row.get(args.image_column), csv_dir)
            image = read_image(image_path)
            if image is None:
                continue

            gray = to_gray(image).astype(np.float32)
            stride = max(1, int(args.phase_autoscale_pixel_stride))
            sample = gray[::stride, ::stride]
            valid = sample[np.isfinite(sample)]
            if valid.size:
                values.append(valid.ravel())

        if values:
            joined = np.concatenate(values)
            ranges[key] = (
                float(np.percentile(joined, args.phase_low_percentile)),
                float(np.percentile(joined, args.phase_high_percentile)),
            )

    return ranges


def display_range_for_image(image_path, display_ranges, args):
    scope = str(args.phase_autoscale_scope).strip().lower()
    if scope == "image":
        return None, None
    if scope in {"csv-root", "root", "vessel"}:
        return display_ranges.get(str(Path(image_path).parent.parent), (None, None))
    if scope in {"csv-all", "all"}:
        return display_ranges.get("__all__", (None, None))
    return None, None


def candidate_stems(stem, kind):
    stems = [stem]

    if kind == "nuc":
        for old, new in (
            ("_Ph_", "_C2_"),
            ("-Ph_", "-C2_"),
            ("_Ph-", "_C2-"),
            ("-Ph-", "-C2-"),
        ):
            if old in stem:
                stems.append(stem.replace(old, new))

    if kind in {"gt", "pred"}:
        suffixes = ("", "_mask", "_masks", "_gt", "_pred")
        stems.extend(stem + suffix for suffix in suffixes)

    return list(dict.fromkeys(stems))


def find_matching_file(input_path, image_stem, kind):
    input_path = Path(input_path)
    if input_path.is_file():
        return input_path

    if not input_path.exists():
        return None

    for stem in candidate_stems(image_stem, kind):
        for ext in VALID_EXTS:
            candidate = input_path / f"{stem}{ext}"
            if candidate.exists():
                return candidate

    lower_targets = {stem.lower() for stem in candidate_stems(image_stem, kind)}
    for file_path in input_path.iterdir():
        if file_path.suffix.lower() in VALID_EXTS and file_path.stem.lower() in lower_targets:
            return file_path

    return None


def candidate_pred_dir_names(pred_dir_name):
    names = [str(pred_dir_name)]
    if "_" in names[0]:
        names.append(names[0].replace("_", "-"))
    if "-" in names[0]:
        names.append(names[0].replace("-", "_"))
    return list(dict.fromkeys(name for name in names if name))


def find_csv_pred_mask(image_path, pred_dir_name):
    for dirname in candidate_pred_dir_names(pred_dir_name):
        pred_dir = image_path.parent.parent / dirname
        preferred = pred_dir / f"{image_path.stem}.tif"
        if preferred.exists():
            return preferred
        match = find_matching_file(pred_dir, image_path.stem, "pred")
        if match is not None:
            return match
    return None


def process_resolved_paths(
    image_path,
    nuc_path,
    pred_path,
    gt_path,
    output_dir,
    evaluator,
    output_stem=None,
    model_name="",
    pred_column="",
    pred_overlay_dir="pred_overlay",
    save_gt_overlay=True,
    warn_missing=True,
    display_options=None,
    compute_metrics=True,
):
    image_path = Path(image_path) if image_path is not None else None
    nuc_path = Path(nuc_path) if nuc_path is not None else None
    pred_path = Path(pred_path) if pred_path is not None else None
    gt_path = Path(gt_path) if gt_path is not None else None

    required_paths = [
        ("image", image_path),
        ("nuc", nuc_path),
        ("pred_mask", pred_path),
    ]
    if save_gt_overlay or compute_metrics:
        required_paths.append(("gt_mask", gt_path))
    missing = collect_missing_paths(required_paths)
    if missing:
        if warn_missing:
            name = image_path.name if image_path is not None else "<missing image>"
            print(f"Skip {name}: missing {', '.join(missing)}")
        return None

    image = read_image(image_path)
    nuc = read_image(nuc_path)
    pred_mask = read_image(pred_path)
    gt_mask = read_image(gt_path) if gt_path is not None and (save_gt_overlay or compute_metrics) else None

    if image is None or nuc is None or pred_mask is None or (
        (save_gt_overlay or compute_metrics) and gt_mask is None
    ):
        print(f"Skip {image_path.name}: failed to read one or more inputs")
        return None

    output_dir = Path(output_dir)
    stem = output_stem or image_path.stem
    display_options = display_options or {}

    pred_overlay = overlay_image_nuc_mask(image, nuc, pred_mask, **display_options)
    pred_save_path = output_dir / pred_overlay_dir / f"{stem}.png"
    write_image(pred_save_path, pred_overlay)

    gt_save_path = ""
    if save_gt_overlay:
        gt_overlay = overlay_image_nuc_mask(image, nuc, gt_mask, **display_options)
        gt_save_path = output_dir / "gt_overlay" / f"{stem}.png"
        write_image(gt_save_path, gt_overlay)

    metrics = {}
    metric_error = ""
    if compute_metrics:
        try:
            metrics = evaluator.compute_metrics(gt_mask, pred_mask)
        except Exception as exc:
            metric_error = str(exc)
            print(f"Metric failed {image_path.name}: {metric_error}")

    row = {
        "model": model_name,
        "pred_column": pred_column,
        "file": image_path.name,
        "image_path": str(image_path),
        "nuc_path": str(nuc_path),
        "pred_mask_path": str(pred_path),
        "gt_mask_path": str(gt_path) if gt_path is not None else "",
        "pred_overlay_path": str(pred_save_path),
        "gt_overlay_path": str(gt_save_path),
        "metric_error": metric_error,
    }
    row.update(metrics)
    return row


def process_one(
    image_path,
    nuc_input,
    pred_input,
    gt_input,
    output_dir,
    evaluator,
    save_gt_overlay=True,
    display_options=None,
    compute_metrics=True,
):
    stem = image_path.stem
    nuc_path = find_matching_file(nuc_input, stem, "nuc")
    pred_path = find_matching_file(pred_input, stem, "pred")
    gt_path = (
        find_matching_file(gt_input, stem, "gt")
        if save_gt_overlay or compute_metrics
        else None
    )
    return process_resolved_paths(
        image_path,
        nuc_path,
        pred_path,
        gt_path,
        output_dir,
        evaluator,
        save_gt_overlay=save_gt_overlay,
        display_options=display_options,
        compute_metrics=compute_metrics,
    )


def read_csv_rows(csv_path):
    csv_path = Path(csv_path)
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        return fieldnames, list(reader)


def resolve_pred_specs(fieldnames, args):
    pred_columns = parse_csv_list(args.pred_columns)
    specs = []
    missing_columns = []

    for column in pred_columns:
        if column in fieldnames:
            specs.append(
                {
                    "model": model_name_from_pred_column(column),
                    "column": column,
                    "pred_dir_name": "",
                }
            )
        else:
            missing_columns.append(column)

    if specs:
        if missing_columns:
            print(f"Warning: missing pred columns ignored: {', '.join(missing_columns)}")
        return specs

    pred_dir_names = parse_csv_list(args.pred_dir_name) or [args.pred_dir_name]
    return [
        {
            "model": model_name_from_pred_dir(pred_dir_name),
            "column": "",
            "pred_dir_name": pred_dir_name,
        }
        for pred_dir_name in pred_dir_names
    ]


def process_csv_dataset(args, evaluator):
    csv_path = Path(args.csv)
    csv_dir = csv_path.parent
    fieldnames, rows = read_csv_rows(csv_path)
    required_columns = [args.image_column, args.nuc_column]
    if args.save_gt_overlay or args.compute_metrics:
        required_columns.append(args.gt_mask_column)
    missing_columns = [column for column in required_columns if column not in fieldnames]
    if missing_columns:
        raise ValueError(f"CSV missing required columns: {', '.join(missing_columns)}")

    rows = [row for row in rows if row_matches_filters(row, args)]

    if args.base_pred_dir_name:
        base_rows = []
        skipped_base_prefilter = 0
        for csv_row in rows:
            image_path = resolve_csv_path(csv_row.get(args.image_column), csv_dir)
            base_pred_path = (
                find_csv_pred_mask(image_path, args.base_pred_dir_name)
                if image_path is not None
                else None
            )
            if base_pred_path is None or not Path(base_pred_path).exists():
                skipped_base_prefilter += 1
                continue
            base_rows.append(csv_row)
        rows = base_rows
        if skipped_base_prefilter:
            print(
                f"Skipped {skipped_base_prefilter} CSV rows without base predictions in "
                f"{args.base_pred_dir_name}"
            )

    autoscale_rows = rows
    process_rows = rows[: args.max_samples] if args.max_samples > 0 else rows

    pred_specs = resolve_pred_specs(fieldnames, args)
    display_options = display_options_from_args(args)
    display_ranges = compute_phase_display_ranges(autoscale_rows, csv_dir, args)
    metric_rows = []
    skipped_missing = 0
    missing_counts = {}
    missing_examples = []

    for row_number, csv_row in enumerate(tqdm(process_rows, desc="Overlay CSV"), start=1):
        image_path = resolve_csv_path(csv_row.get(args.image_column), csv_dir)
        nuc_path = resolve_csv_path(csv_row.get(args.nuc_column), csv_dir)
        gt_path = (
            resolve_csv_path(csv_row.get(args.gt_mask_column), csv_dir)
            if args.gt_mask_column in fieldnames
            else None
        )

        phase_min, phase_max = display_range_for_image(image_path, display_ranges, args)
        row_display_options = {
            **display_options,
            "phase_display_min": phase_min,
            "phase_display_max": phase_max,
        }

        for pred_index, pred_spec in enumerate(pred_specs):
            model_name = pred_spec["model"]
            pred_column = pred_spec["column"]
            if pred_column:
                pred_path = resolve_csv_path(csv_row.get(pred_column), csv_dir)
            else:
                pred_path = find_csv_pred_mask(image_path, pred_spec["pred_dir_name"]) if image_path is not None else None

            missing = collect_missing_paths(
                [
                    ("image", image_path),
                    ("nuc", nuc_path),
                    (f"{model_name}_pred_mask", pred_path),
                ]
                + ([("gt_mask", gt_path)] if args.save_gt_overlay or args.compute_metrics else [])
            )
            if missing:
                skipped_missing += 1
                for name in missing:
                    missing_counts[name] = missing_counts.get(name, 0) + 1
                if len(missing_examples) < 10:
                    missing_examples.append((row_number, model_name, csv_row.get(args.image_column, ""), missing))
                continue

            row_output_dir = Path(args.output_dir) if args.output_dir else image_path.parent.parent
            row = process_resolved_paths(
                image_path,
                nuc_path,
                pred_path,
                gt_path,
                row_output_dir,
                evaluator,
                output_stem=csv_output_stem(image_path, row_number),
                model_name=model_name,
                pred_column=pred_column,
                pred_overlay_dir=model_overlay_dir_for_index(args, model_name, pred_index),
                save_gt_overlay=args.save_gt_overlay,
                warn_missing=False,
                display_options=row_display_options,
                compute_metrics=args.compute_metrics,
            )
            if row is not None:
                row["_output_dir"] = str(row_output_dir)
                metric_rows.append(row)

    if skipped_missing:
        counts = ", ".join(f"{name}={count}" for name, count in sorted(missing_counts.items()))
        print(f"Skipped {skipped_missing} CSV rows with missing inputs: {counts}")
        for row_number, model_name, image_value, missing in missing_examples:
            print(f"  row {row_number} [{model_name}]: missing {', '.join(missing)} for {image_value}")

    return metric_rows


def write_metrics_csv(rows, csv_path):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    rows_to_write = list(rows)
    if rows_to_write:
        summary = {"file": "MEAN"}
        for field in METRIC_FIELDS:
            values = [
                row[field]
                for row in rows_to_write
                if isinstance(row.get(field), (int, float, np.integer, np.floating))
            ]
            if values:
                summary[field] = round(float(np.mean(values)), 4)
        rows_to_write.append(summary)

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows_to_write:
            writer.writerow(row)


def write_grouped_metrics_csv(rows, metrics_csv_name):
    grouped = {}
    for row in rows:
        output_dir = row.get("_output_dir")
        if output_dir:
            model_name = row.get("model", "")
            grouped.setdefault((output_dir, model_name), []).append(row)

    metrics_paths = []
    for (output_dir, model_name), group_rows in sorted(grouped.items()):
        csv_path = metrics_csv_for_group(metrics_csv_name, output_dir, model_name)
        write_metrics_csv(group_rows, csv_path)
        metrics_paths.append(csv_path)

    return metrics_paths


def display_options_from_args(args):
    return {
        "mask_color": parse_bgr_color(args.mask_color),
        "mask_mode": args.mask_mode,
        "mask_alpha": args.mask_alpha,
        "outline_alpha": args.outline_alpha,
        "outline_width": args.outline_width,
        "phase_alpha": args.phase_alpha,
        "nuc_alpha": args.nuc_alpha,
        "view_mode": args.view_mode,
        "label_panels": args.label_panels,
        "panel_separator": args.panel_separator,
        "phase_low_percentile": args.phase_low_percentile,
        "phase_high_percentile": args.phase_high_percentile,
        "phase_gamma": args.phase_gamma,
        "phase_contrast": args.phase_contrast,
        "phase_brightness": args.phase_brightness,
        "phase_clahe": args.phase_clahe,
        "phase_method": args.phase_method,
        "phase_bg_sigma": args.phase_bg_sigma,
        "nuc_low_percentile": args.nuc_low_percentile,
        "nuc_high_percentile": args.nuc_high_percentile,
        "nuc_gamma": args.nuc_gamma,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create image+nuc+pred_mask / image+nuc+gt_mask overlays and a pred-vs-gt metrics table."
    )
    parser.add_argument("--csv", default=CONFIG["csv"], help="Dataset CSV with image/nuc/GT paths. Use empty string for directory mode.")
    parser.add_argument("--image", default=CONFIG["image"], help="Image file or image directory.")
    parser.add_argument("--nuc", default=CONFIG["nuc"], help="Nuclear image file or directory.")
    parser.add_argument("--pred-mask", default=CONFIG["pred_mask"], help="Predicted mask file or directory.")
    parser.add_argument("--gt-mask", default=CONFIG["gt_mask"], help="GT mask file or directory.")
    parser.add_argument(
        "--output-dir",
        default=CONFIG["output_dir"],
        help="Output directory. In CSV mode, empty saves next to image/mask directories.",
    )
    parser.add_argument("--metrics-csv", default=CONFIG["metrics_csv"], help="Metrics CSV file name or path.")
    parser.add_argument("--image-column", default=CONFIG["image_column"], help="CSV column containing image paths.")
    parser.add_argument("--nuc-column", default=CONFIG["nuc_column"], help="CSV column containing nuclear channel paths.")
    parser.add_argument("--gt-mask-column", default=CONFIG["gt_mask_column"], help="CSV column containing GT mask paths.")
    parser.add_argument(
        "--pred-columns",
        default=CONFIG["pred_columns"],
        help="Comma-separated CSV prediction columns. If none exist, --pred-dir-name is used.",
    )
    parser.add_argument(
        "--pred-dir-name",
        default=CONFIG["pred_dir_name"],
        help="Predicted mask directory name(s) under image_path.parent.parent. Use comma-separated names for multiple models.",
    )
    parser.add_argument(
        "--pred-overlay-dir-name",
        default=CONFIG["pred_overlay_dir_name"],
        help="Optional output overlay directory name(s). Use comma-separated names to match multiple prediction inputs.",
    )
    parser.add_argument(
        "--base-pred-dir-name",
        default=CONFIG["base_pred_dir_name"],
        help="Optional prediction directory used to filter CSV samples before processing all models.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=CONFIG["max_samples"],
        help="Process only the first N CSV rows. Use 0 for all rows.",
    )
    parser.add_argument(
        "--no-gt-overlay",
        dest="save_gt_overlay",
        action="store_false",
        default=CONFIG["save_gt_overlay"],
        help="Skip saving GT overlay images. GT masks are still used for metrics.",
    )
    parser.add_argument(
        "--no-metrics",
        dest="compute_metrics",
        action="store_false",
        default=CONFIG["compute_metrics"],
        help="Skip GT metric computation and metrics CSV writing.",
    )
    parser.add_argument(
        "--include-cell-type",
        default=CONFIG["include_cell_type"],
        help="Process only CSV rows whose cell_type matches this value.",
    )
    parser.add_argument(
        "--include-path-contains",
        default=CONFIG["include_path_contains"],
        help="Process only CSV rows whose image path contains this substring.",
    )
    parser.add_argument("--iou-threshold", type=float, default=CONFIG["iou_threshold"], help="Instance match IoU threshold.")
    parser.add_argument(
        "--min-instance-size",
        type=int,
        default=CONFIG["min_instance_size"],
        help="Remove instances smaller than this many pixels before instance metrics. Use 0 to keep all.",
    )
    parser.add_argument(
        "--view-mode",
        choices=("overlay", "layers"),
        default=CONFIG["view_mode"],
        help="Output either a single overlay or a three-panel layer view.",
    )
    parser.add_argument(
        "--phase-autoscale-scope",
        choices=("image", "csv-root", "csv-all"),
        default=CONFIG["phase_autoscale_scope"],
        help="Phase display autoscale scope. csv-root approximates Incucyte vessel-level display.",
    )
    parser.add_argument(
        "--phase-autoscale-max-images",
        type=int,
        default=CONFIG["phase_autoscale_max_images"],
        help="Maximum images sampled per autoscale group. Use 0 for all.",
    )
    parser.add_argument(
        "--phase-autoscale-pixel-stride",
        type=int,
        default=CONFIG["phase_autoscale_pixel_stride"],
        help="Pixel stride used when sampling images for phase autoscale.",
    )
    parser.add_argument(
        "--phase-low-percentile",
        type=float,
        default=CONFIG["phase_low_percentile"],
        help="Lower percentile for phase display autoscale.",
    )
    parser.add_argument(
        "--phase-high-percentile",
        type=float,
        default=CONFIG["phase_high_percentile"],
        help="Upper percentile for phase display autoscale.",
    )
    parser.add_argument(
        "--phase-gamma",
        type=float,
        default=CONFIG["phase_gamma"],
        help="Gamma for phase display after autoscale. Values below 1 brighten dim structures.",
    )
    parser.add_argument(
        "--phase-contrast",
        type=float,
        default=CONFIG["phase_contrast"],
        help="Display-only phase contrast multiplier around mid-gray.",
    )
    parser.add_argument(
        "--phase-brightness",
        type=float,
        default=CONFIG["phase_brightness"],
        help="Display-only phase brightness offset in normalized units, e.g. 0.05.",
    )
    parser.add_argument(
        "--phase-clahe",
        action="store_true",
        default=CONFIG["phase_clahe"],
        help="Apply CLAHE to the phase display after autoscale.",
    )
    parser.add_argument(
        "--phase-method",
        choices=("percentile", "bg-flat", "background-flat", "background-flatten", "flatten"),
        default=CONFIG["phase_method"],
        help="Phase display transform. bg-flat subtracts a blurred background before autoscale.",
    )
    parser.add_argument(
        "--phase-bg-sigma",
        type=float,
        default=CONFIG["phase_bg_sigma"],
        help="Gaussian sigma for bg-flat phase background estimation.",
    )
    parser.add_argument(
        "--no-panel-labels",
        dest="label_panels",
        action="store_false",
        default=CONFIG["label_panels"],
        help="Do not add label bars above layer-view panels.",
    )
    parser.add_argument(
        "--panel-separator",
        type=int,
        default=CONFIG["panel_separator"],
        help="Separator width between layer-view panels.",
    )
    parser.add_argument(
        "--mask-mode",
        choices=("outline", "blend", "overlay", "none"),
        default=CONFIG["mask_mode"],
        help="Mask visualization mode. Outline keeps the phase image most visible.",
    )
    parser.add_argument(
        "--mask-color",
        default=CONFIG["mask_color"],
        help="Mask color name or B,G,R triplet, e.g. green or 0,255,0.",
    )
    parser.add_argument(
        "--mask-alpha",
        type=float,
        default=CONFIG["mask_alpha"],
        help="Mask fill alpha for blend mode.",
    )
    parser.add_argument(
        "--outline-alpha",
        type=float,
        default=CONFIG["outline_alpha"],
        help="Mask outline alpha.",
    )
    parser.add_argument(
        "--outline-width",
        type=int,
        default=CONFIG["outline_width"],
        help="Mask outline width in display pixels.",
    )
    parser.add_argument(
        "--phase-alpha",
        type=float,
        default=CONFIG["phase_alpha"],
        help="Phase layer alpha used when composing nuc/pred overlay panels.",
    )
    parser.add_argument(
        "--nuc-alpha",
        type=float,
        default=CONFIG["nuc_alpha"],
        help="Red nuclear-channel overlay alpha.",
    )
    parser.add_argument(
        "--nuc-low-percentile",
        type=float,
        default=CONFIG["nuc_low_percentile"],
        help="Lower percentile for nuclear-channel display autoscale.",
    )
    parser.add_argument(
        "--nuc-high-percentile",
        type=float,
        default=CONFIG["nuc_high_percentile"],
        help="Upper percentile for nuclear-channel display autoscale.",
    )
    parser.add_argument(
        "--nuc-gamma",
        type=float,
        default=CONFIG["nuc_gamma"],
        help="Gamma for nuclear-channel display after autoscale.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    evaluator = SegmentationEvaluator(
        iou_threshold=args.iou_threshold,
        min_instance_size=args.min_instance_size,
    )

    if args.csv:
        csv_path = Path(args.csv)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV path does not exist: {csv_path}")
        metric_rows = process_csv_dataset(args, evaluator)
        done = len(metric_rows)
    else:
        required = {
            "image": args.image,
            "nuc": args.nuc,
            "pred_mask": args.pred_mask,
            "output_dir": args.output_dir,
        }
        if args.save_gt_overlay or args.compute_metrics:
            required["gt_mask"] = args.gt_mask
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ValueError(
                "Missing paths: "
                + ", ".join(missing)
                + ". Fill CONFIG in this file or pass command-line arguments."
            )

        image_input = Path(args.image)
        path_checks = [
            ("image", args.image),
            ("nuc", args.nuc),
            ("pred_mask", args.pred_mask),
        ]
        if args.save_gt_overlay or args.compute_metrics:
            path_checks.append(("gt_mask", args.gt_mask))
        for name, path_value in path_checks:
            path = Path(path_value)
            if not path.exists():
                raise FileNotFoundError(f"{name} path does not exist: {path}")

        image_files = list_files(image_input)
        if not image_files:
            print(f"No image files found: {image_input}")
            return

        display_options = display_options_from_args(args)
        done = 0
        metric_rows = []
        for image_path in tqdm(image_files, desc="Overlay"):
            row = process_one(
                image_path,
                args.nuc,
                args.pred_mask,
                args.gt_mask,
                args.output_dir,
                evaluator,
                save_gt_overlay=args.save_gt_overlay,
                display_options=display_options,
                compute_metrics=args.compute_metrics,
            )
            if row is not None:
                done += 1
                metric_rows.append(row)

    if args.csv and not args.output_dir:
        output_message = "image/mask sibling directories"
    else:
        output_message = args.output_dir

    if args.compute_metrics:
        if args.csv:
            metrics_paths = write_grouped_metrics_csv(metric_rows, args.metrics_csv)
        else:
            metrics_csv = Path(args.metrics_csv)
            if not metrics_csv.is_absolute():
                metrics_csv = Path(args.output_dir) / metrics_csv
            write_metrics_csv(metric_rows, metrics_csv)
            metrics_paths = [metrics_csv]
    else:
        metrics_paths = []

    print(f"Done. Saved {done} samples to: {output_message}")
    if len(metrics_paths) == 1:
        print(f"Metrics table: {metrics_paths[0]}")
    elif metrics_paths:
        print(f"Metrics tables: {len(metrics_paths)} files")
        for path in metrics_paths[:10]:
            print(f"  {path}")
        if len(metrics_paths) > 10:
            print(f"  ... {len(metrics_paths) - 10} more")
    else:
        if args.compute_metrics:
            print("Metrics table: no processed samples")
        else:
            print("Metrics table: skipped (--no-metrics)")


if __name__ == "__main__":
    main()
"""
python overlay_image_nuc_masks.py

"""
