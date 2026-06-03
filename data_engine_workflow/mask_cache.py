"""Mask cache paths and compatibility helpers for data engine inference."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import numpy as np
import tifffile

from .utils import ensure_dir

logger = logging.getLogger(__name__)


def sanitize_mask_component(value: Any, default: str = "unknown") -> str:
    """Return a filesystem-safe component while preserving readable cell type names."""
    text = str(value).strip() if value is not None else ""
    if not text:
        return default
    text = re.sub(r"[^\w.-]+", "_", text, flags=re.UNICODE)
    return text.strip("._") or default


def mask_cache_stem(row: Any) -> str:
    """Readable unique-enough cache stem: cell_type_original-image-stem."""
    cell_type = sanitize_mask_component(row.get("cell_type", ""))
    file_stem = row.get("file_stem") or Path(str(row["file_path"])).stem
    return f"{cell_type}_{sanitize_mask_component(file_stem)}"


def mask_suffix(cfg: dict) -> str:
    return ".npy" if cfg.get("inference", {}).get("save_format", "tif") == "npy" else ".tif"


def base_mask_path(masks_dir: Union[str, Path], row: Any, suffix: str = ".tif") -> Path:
    return Path(masks_dir) / "base" / f"{mask_cache_stem(row)}{suffix}"


def tta_mask_path(
    masks_dir: Union[str, Path],
    transform_name: str,
    row: Any,
    suffix: str = ".tif",
    cache_version: Optional[str] = None,
) -> Path:
    root = Path(masks_dir) / "tta"
    if cache_version:
        root = root / sanitize_mask_component(cache_version)
    return root / sanitize_mask_component(transform_name) / f"{mask_cache_stem(row)}{suffix}"


def legacy_base_mask_paths(
    masks_dir: Union[str, Path],
    row: Any,
    suffix: str = ".tif",
) -> Iterable[Path]:
    root = Path(masks_dir)
    image_id = str(row["image_id"])
    yield root / f"{image_id}{suffix}"
    yield root / "base" / f"{image_id}{suffix}"


def resolve_base_mask_path(
    masks_dir: Union[str, Path],
    row: Any,
    suffix: str = ".tif",
    materialize_legacy: bool = True,
) -> Optional[Path]:
    """Resolve preferred base cache path, linking an old hash cache when possible."""
    preferred = base_mask_path(masks_dir, row, suffix)
    if preferred.exists():
        return preferred

    for legacy in legacy_base_mask_paths(masks_dir, row, suffix):
        if not legacy.exists():
            continue
        if materialize_legacy:
            try:
                ensure_dir(preferred.parent)
                os.link(legacy, preferred)
                return preferred
            except FileExistsError:
                return preferred
            except OSError as exc:
                logger.debug("Could not hard-link legacy mask %s: %s", legacy, exc)
        return legacy
    return None


def load_mask(path: Union[str, Path]) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(str(path))
    return tifffile.imread(str(path))
