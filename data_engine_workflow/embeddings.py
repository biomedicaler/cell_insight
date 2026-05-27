"""Placeholder for embedding-based features (future extension)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import pandas as pd

from .utils import save_table

logger = logging.getLogger(__name__)


def run_embeddings(
    metadata_df: pd.DataFrame,
    output_parquet: Union[str, Path],
    cfg: Dict[str, Any],
    force: bool = False,
) -> pd.DataFrame:
    """Placeholder: compute image embeddings for diversity selection."""
    output_parquet = Path(output_parquet)
    if output_parquet.exists() and not force:
        return pd.read_parquet(output_parquet)

    df = metadata_df[["image_id"]].copy()
    df["embedding_status"] = "not_implemented"
    save_table(df, output_parquet)
    logger.info("Embeddings module is a placeholder in v1")
    return df
