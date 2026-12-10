"""Shared deterministic preprocessing for validation and deployment inference."""
from pathlib import Path
import cv2
import numpy as np
import tifffile
from ..utils.transforms import normalize_img


def read_image(path):
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        image = tifffile.imread(path)
    else:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise OSError(f"Cannot read image: {path}")
        if image.ndim == 3 and image.shape[-1] >= 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def evaluation_channels(image):
    """HW/HWC -> HWC, three channels; missing channels are zeros, never random."""
    image = np.asarray(image)
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3 or image.shape[-1] < 1:
        raise ValueError(f"Expected HW or HWC image, got {image.shape}")
    if image.shape[-1] < 3:
        image = np.concatenate([image, np.zeros((*image.shape[:2], 3-image.shape[-1]), dtype=image.dtype)], axis=-1)
    return image[..., :3]


def preprocess_image(image, config=None):
    settings = config or {}
    return normalize_img(evaluation_channels(image).astype(np.float32, copy=False),
        normalize=settings.get("normalize", True), invert=settings.get("invert", False), axis=-1)
