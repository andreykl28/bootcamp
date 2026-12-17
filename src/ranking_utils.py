"""Shared ranking group, normalization, categorical alignment, and submission helpers."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd


def ensure_contiguous_groups(search_ids) -> np.ndarray:
    """Factorize search_ids and verify that every group occupies a contiguous block."""
    if len(search_ids) == 0:
        return np.empty(0, dtype=np.int64)
    codes = pd.factorize(search_ids, sort=False)[0]
    if (codes < 0).any():
        raise ValueError("search_ids contain missing values.")
    if codes.size > 1 and not np.all(codes[1:] >= codes[:-1]):
        raise ValueError("Rows for each search_id must be contiguous.")
    return codes


def get_group_sizes(search_ids) -> np.ndarray:
    """Return contiguous group sizes preserving row order."""
    codes = ensure_contiguous_groups(search_ids)
    if codes.size == 0:
        return np.empty(0, dtype=np.int64)
    return np.bincount(codes)


def filter_positive_mask(search_ids, y: np.ndarray) -> np.ndarray:
    """Return a row mask keeping searches with at least one target > 0."""
    codes = ensure_contiguous_groups(search_ids)
    if codes.size == 0:
        return np.empty(0, dtype=bool)
    has_pos = np.bincount(codes, weights=(np.asarray(y) > 0).astype(np.int32)) > 0
    return has_pos[codes]


def within_search_zscore(scores: np.ndarray, sid_codes: np.ndarray) -> np.ndarray:
    """Normalize scores per search group to mean=0, std=1; singletons/constants become 0."""
    arr = np.asarray(scores, dtype=np.float64)
    codes = np.asarray(sid_codes, dtype=np.int64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if arr.shape != codes.shape:
        raise ValueError("scores and sid_codes must have identical shape.")

    finite = np.isfinite(arr)
    safe = np.where(finite, arr, 0.0)
    f_counts = np.bincount(codes, weights=finite.astype(np.float64))
    sums = np.bincount(codes, weights=safe)
    means = (sums / np.maximum(f_counts, 1.0))[codes]

    diff = np.where(finite, safe - means, 0.0)
    sq_sum = np.bincount(codes, weights=diff * diff)
    var = np.where(f_counts > 1.0, sq_sum / np.maximum(f_counts - 1.0, 1.0), 0.0)
    stds = np.sqrt(var)[codes]

    valid = finite & (f_counts[codes] > 1.0) & (stds > 1e-8)
    safe_stds = np.where(valid, stds, 1.0)
    return np.where(valid, diff / safe_stds, 0.0)


def fit_categorical_dtypes(
    X_train: pd.DataFrame,
    cat_cols: Sequence[str],
    X_test: pd.DataFrame | None = None,
) -> Dict[str, pd.CategoricalDtype]:
    """Build shared CategoricalDtypes (sorted union if X_test given) for train/test consistency."""
    dtypes: Dict[str, pd.CategoricalDtype] = {}
    for col in cat_cols:
        tr_vals = X_train[col].to_numpy()
        if X_test is not None:
            cats = np.union1d(tr_vals, X_test[col].to_numpy())
        else:
            cats = np.unique(tr_vals)
        dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        X_train[col] = X_train[col].astype(dtype)
        if X_test is not None:
            X_test[col] = X_test[col].astype(dtype)
        dtypes[col] = dtype
    return dtypes


def apply_categorical_dtypes(
    X: pd.DataFrame,
    cat_dtypes: Dict[str, pd.CategoricalDtype],
) -> None:
    """Cast categorical columns in-place using pre-fitted CategoricalDtypes."""
    for col, dtype in cat_dtypes.items():
        X[col] = X[col].astype(dtype)


def set_int_dtypes(X: pd.DataFrame, cat_cols: Sequence[str]) -> None:
    """Cast categorical columns in-place to int32 (e.g., for CatBoost)."""
    for col in cat_cols:
        X[col] = X[col].astype(np.int32)


def sanitize_predictions(scores: np.ndarray, context: str = "predictions") -> np.ndarray:
    """Replace any NaN/Inf predictions with 0.0 while logging a warning."""
    arr = np.asarray(scores, dtype=np.float64)
    bad = ~np.isfinite(arr)
    n_bad = int(bad.sum())
    if n_bad > 0:
        print(f"  [Warning] Replacing {n_bad} non-finite score(s) in {context} with 0.0")
        return np.where(bad, 0.0, arr)
    return arr


def save_and_pack_submission(
    search_ids,
    item_ids,
    scores: np.ndarray,
    data_dir: Path,
    out_dir: Path,
) -> Path:
    """Write validated submission.csv and run pack_submission.py to produce submission-top10.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_scores = sanitize_predictions(scores, context="test submission")

    sub_csv = out_dir / "submission.csv"
    pd.DataFrame(
        {
            "search_id": search_ids,
            "item_id": item_ids,
            "score": clean_scores,
        }
    ).to_csv(sub_csv, index=False)
    print(f"  Saved {sub_csv} ({len(clean_scores):,} rows)")

    packed_txt = out_dir / "submission-top10.txt"
    if packed_txt.exists():
        packed_txt.unlink()

    subprocess.run(
        [
            sys.executable,
            str(data_dir / "pack_submission.py"),
            str(sub_csv),
            "--candidates",
            str(data_dir / "test.csv.gz"),
            "--output",
            str(packed_txt),
        ],
        check=True,
    )
    return packed_txt
