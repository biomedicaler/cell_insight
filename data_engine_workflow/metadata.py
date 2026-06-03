"""Metadata parsing for Incucyte-style live-cell image filenames."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from .utils import (
    compute_time_stages,
    ensure_dir,
    is_edge_well,
    iter_image_files,
    save_table,
)

logger = logging.getLogger(__name__)

# F7-5-Ph_T018.tif, F7_5_Ph_T018.tif, or G1_5_相差_T036.tif.
DEFAULT_PATTERN = (
    r"^(?P<well_row>[A-H])(?P<well_col>\d{1,2})[-_]+"
    r"(?P<fov_id>\d+)[-_]+(?P<modality>[^-_]+)[-_]+"
    r"T(?P<time_index>\d+)\.(?P<ext>tif|tiff|png)$"
)


def parse_filename(
    file_name: str,
    pattern: str = DEFAULT_PATTERN,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse a single filename into structured metadata.

    Returns (parsed_dict, error_message). error_message is None on success.
    """
    name = Path(file_name).name
    try:
        m = re.match(pattern, name, re.IGNORECASE)
        if not m:
            return None, f"filename does not match pattern: {name}"
        gd = m.groupdict()
        well_row = gd["well_row"].upper()
        well_col = int(gd["well_col"])
        well_id = f"{well_row}{well_col}"
        fov_id = int(gd["fov_id"])
        return {
            "file_name": name,
            "well_id": well_id,
            "position_id": f"{well_id}-{fov_id}",
            "well_row": well_row,
            "well_col": well_col,
            "is_edge_well": is_edge_well(well_row, well_col),
            "fov_id": fov_id,
            "modality": gd["modality"],
            "time_index": int(gd["time_index"]),
        }, None
    except Exception as exc:
        return None, f"{name}: {exc}"


def load_cell_type_map(cell_type_csv: Optional[Union[str, Path]]) -> Dict[str, str]:
    """Load mapping from image_path or file_name to cell_type."""
    if cell_type_csv is None:
        return {}
    path = Path(cell_type_csv)
    if not path.exists():
        logger.warning("cell_type csv not found: %s", path)
        return {}
    df = pd.read_csv(path)
    mapping: Dict[str, str] = {}
    key_cols = [c for c in ("image_path", "file_path", "file_name", "image_id") if c in df.columns]
    if "cell_type" not in df.columns or not key_cols:
        logger.warning("cell_type csv missing required columns")
        return {}
    for _, row in df.iterrows():
        ct = str(row["cell_type"]) if pd.notna(row["cell_type"]) else ""
        for col in key_cols:
            val = row[col]
            if pd.notna(val):
                mapping[str(val)] = ct
                mapping[Path(str(val)).name] = ct
                mapping[Path(str(val)).stem] = ct
    return mapping


def lookup_cell_type(
    file_path: Path,
    cell_type_map: Dict[str, str],
) -> str:
    """Resolve cell_type from map using path, name, or stem."""
    candidates = [
        str(file_path),
        file_path.name,
        file_path.stem,
    ]
    for key in candidates:
        if key in cell_type_map:
            return cell_type_map[key]
    return ""


def make_unique_image_id(file_path: Union[str, Path]) -> str:
    """Stable image id that avoids collisions across experiments with repeated file names."""
    fp = Path(file_path)
    digest = hashlib.sha1(str(fp.resolve()).encode("utf-8")).hexdigest()[:10]
    return f"{fp.stem}_{digest}"


def _build_metadata_record(
    file_path: Path,
    cell_type: str,
    pattern: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    parsed, err = parse_filename(file_path.name, pattern=pattern)
    if parsed is None:
        return None, err
    return {
        "image_id": make_unique_image_id(file_path),
        "file_path": str(file_path.resolve()),
        "file_stem": file_path.stem,
        **parsed,
        "cell_type": cell_type,
        "time_stage": "unknown",
    }, None


def parse_metadata_from_files(
    image_root: Union[str, Path],
    cell_type_csv: Optional[Union[str, Path]] = None,
    pattern: str = DEFAULT_PATTERN,
    error_log_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Scan image_root and build metadata table."""
    image_root = Path(image_root)
    cell_type_map = load_cell_type_map(cell_type_csv)
    records: List[Dict[str, Any]] = []
    errors: List[str] = []

    for fp in iter_image_files(image_root):
        record, err = _build_metadata_record(
            file_path=fp,
            cell_type=lookup_cell_type(fp, cell_type_map),
            pattern=pattern,
        )
        if record is None:
            errors.append(f"{fp}: {err}")
            continue
        records.append(record)

    df = pd.DataFrame(records)
    if not df.empty:
        df["time_stage"] = compute_time_stages(
            df,
            group_cols=["cell_type", "well_id", "fov_id", "modality"],
        )

    if error_log_path and errors:
        log_path = Path(error_log_path)
        ensure_dir(log_path.parent)
        log_path.write_text("\n".join(errors), encoding="utf-8")
        logger.warning("Metadata parse errors: %d (see %s)", len(errors), log_path)

    return df


def parse_metadata_from_csv(
    input_csv: Union[str, Path],
    pattern: str = DEFAULT_PATTERN,
    error_log_path: Optional[Union[str, Path]] = None,
    require_existing: bool = True,
) -> pd.DataFrame:
    """Build metadata from a CSV with image_path and cell_type columns."""
    csv_path = Path(input_csv)
    df = pd.read_csv(csv_path)
    required = {"image_path", "cell_type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata csv missing columns: {sorted(missing)}")

    records: List[Dict[str, Any]] = []
    errors: List[str] = []
    seen_ids: set[str] = set()

    for row_idx, row in df.iterrows():
        raw_path = row.get("image_path")
        if pd.isna(raw_path) or str(raw_path).strip() == "":
            errors.append(f"row {row_idx}: empty image_path")
            continue
        fp = Path(str(raw_path))
        if require_existing and not fp.exists():
            errors.append(f"{fp}: file does not exist")
            continue
        cell_type = "" if pd.isna(row.get("cell_type")) else str(row.get("cell_type"))
        record, err = _build_metadata_record(fp, cell_type, pattern=pattern)
        if record is None:
            errors.append(f"{fp}: {err}")
            continue
        if record["image_id"] in seen_ids:
            errors.append(f"{fp}: duplicate image_id {record['image_id']}")
            continue
        seen_ids.add(record["image_id"])
        records.append(record)

    out = pd.DataFrame(records)
    if not out.empty:
        out["time_stage"] = compute_time_stages(
            out,
            group_cols=["cell_type", "well_id", "fov_id", "modality"],
        )

    if error_log_path and errors:
        log_path = Path(error_log_path)
        ensure_dir(log_path.parent)
        log_path.write_text("\n".join(errors), encoding="utf-8")
        logger.warning("Metadata csv skipped rows: %d (see %s)", len(errors), log_path)

    return out


def run_metadata_parsing(
    image_root: Optional[Union[str, Path]],
    output_parquet: Union[str, Path],
    output_csv: Optional[Union[str, Path]] = None,
    cell_type_csv: Optional[Union[str, Path]] = None,
    input_csv: Optional[Union[str, Path]] = None,
    pattern: str = DEFAULT_PATTERN,
    require_existing: bool = True,
    force: bool = False,
) -> pd.DataFrame:
    """Parse metadata and save to parquet/csv."""
    output_parquet = Path(output_parquet)
    if output_parquet.exists() and not force:
        logger.info("Metadata exists, skipping: %s", output_parquet)
        return pd.read_parquet(output_parquet)

    error_log = output_parquet.parent / "metadata_parse_errors.log"
    if input_csv is not None:
        df = parse_metadata_from_csv(
            input_csv=input_csv,
            pattern=pattern,
            error_log_path=error_log,
            require_existing=require_existing,
        )
    else:
        if image_root is None:
            raise ValueError("image_root is required when input_csv is not provided")
        df = parse_metadata_from_files(
            image_root=image_root,
            cell_type_csv=cell_type_csv,
            pattern=pattern,
            error_log_path=error_log,
        )
    csv_path = output_csv or output_parquet.with_suffix(".csv")
    save_table(df, output_parquet, csv_path)
    logger.info("Saved metadata: %d rows -> %s", len(df), output_parquet)
    return df
