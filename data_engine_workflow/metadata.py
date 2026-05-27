"""Metadata parsing for Incucyte-style live-cell image filenames."""

from __future__ import annotations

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
    make_image_id,
    save_table,
)

logger = logging.getLogger(__name__)

# G1_5_相差_T036.tif  or  G1_5_Ph_T036.tif
DEFAULT_PATTERN = (
    r"^(?P<well_row>[A-H])(?P<well_col>\d{1,2})_"
    r"(?P<fov_id>\d+)_(?P<modality>[^_]+)_"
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
        return {
            "file_name": name,
            "well_id": well_id,
            "well_row": well_row,
            "well_col": well_col,
            "is_edge_well": is_edge_well(well_row, well_col),
            "fov_id": int(gd["fov_id"]),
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
        parsed, err = parse_filename(fp.name, pattern=pattern)
        if parsed is None:
            errors.append(f"{fp}: {err}")
            continue
        record = {
            "image_id": make_image_id(fp),
            "file_path": str(fp.resolve()),
            **parsed,
            "cell_type": lookup_cell_type(fp, cell_type_map),
            "time_stage": "unknown",
        }
        records.append(record)

    df = pd.DataFrame(records)
    if not df.empty:
        df["time_stage"] = compute_time_stages(df)

    if error_log_path and errors:
        log_path = Path(error_log_path)
        ensure_dir(log_path.parent)
        log_path.write_text("\n".join(errors), encoding="utf-8")
        logger.warning("Metadata parse errors: %d (see %s)", len(errors), log_path)

    return df


def run_metadata_parsing(
    image_root: Union[str, Path],
    output_parquet: Union[str, Path],
    output_csv: Optional[Union[str, Path]] = None,
    cell_type_csv: Optional[Union[str, Path]] = None,
    pattern: str = DEFAULT_PATTERN,
    force: bool = False,
) -> pd.DataFrame:
    """Parse metadata and save to parquet/csv."""
    output_parquet = Path(output_parquet)
    if output_parquet.exists() and not force:
        logger.info("Metadata exists, skipping: %s", output_parquet)
        return pd.read_parquet(output_parquet)

    error_log = output_parquet.parent / "metadata_parse_errors.log"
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
