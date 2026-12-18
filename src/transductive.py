"""Leak-free transductive item, category, and location aggregates across train and test."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _split_item_popularity(
    raw_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sample-rate-adjusted and within-search item impression features for one split."""
    n = len(raw_df)
    if n == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty

    item_codes = pd.factorize(raw_df["item_id"], sort=False)[0]
    counts = np.bincount(item_codes).astype(np.float64)
    imp_cnt = counts[item_codes]

    scale = max(n / 1e6, 1e-6)
    log_imp_rate = np.log1p(np.clip((imp_cnt - 1.0) / scale, 0.0, None)).astype(np.float32)

    log_cnt = pd.Series(np.log1p(imp_cnt).astype(np.float32), index=raw_df.index)
    sid_codes = pd.factorize(raw_df["search_id"], sort=False)[0]
    g = log_cnt.groupby(sid_codes, sort=False)
    diff_search = (log_cnt.to_numpy(dtype=np.float32) - g.transform("mean").to_numpy(dtype=np.float32)).astype(np.float32)
    pct_rank = g.rank(pct=True, method="average").to_numpy(dtype=np.float32)
    return log_imp_rate, diff_search, pct_rank


def compute_transductive_arrays(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute target-free aggregate arrays across train and test as flat dicts (zero concat copies)."""
    n_tr = len(train_raw)
    n_tot = n_tr + len(test_raw)

    pctr = np.concatenate([
        train_raw["pctr"].to_numpy(dtype=np.float32),
        test_raw["pctr"].to_numpy(dtype=np.float32),
    ])
    price = np.concatenate([
        train_raw["price"].to_numpy(dtype=np.float32),
        test_raw["price"].to_numpy(dtype=np.float32),
    ])
    age = np.concatenate([
        train_raw["item_age_days"].to_numpy(dtype=np.float32),
        test_raw["item_age_days"].to_numpy(dtype=np.float32),
    ])
    cat = np.concatenate([
        train_raw["category"].to_numpy(dtype=np.int32),
        test_raw["category"].to_numpy(dtype=np.int32),
    ])
    loc = np.concatenate([
        train_raw["location_id"].to_numpy(dtype=np.int32),
        test_raw["location_id"].to_numpy(dtype=np.int32),
    ])

    is_zero = (~np.isfinite(price)) | (price <= 0)
    lp = np.log1p(np.clip(np.where(np.isfinite(price), price, 0.0), 0.0, None)).astype(np.float32)
    la = np.log1p(np.clip(np.where(np.isfinite(age), age, 0.0), 0.0, None)).astype(np.float32)

    tr_rate, tr_diff_s, tr_rank_s = _split_item_popularity(train_raw)
    te_rate, te_diff_s, te_rank_s = _split_item_popularity(test_raw)

    item_series = pd.concat([train_raw["item_id"], test_raw["item_id"]], axis=0, ignore_index=True)
    item_codes = pd.factorize(item_series, sort=False)[0]
    del item_series

    # Leave-one-out item pctr across combined train+test
    finite_pctr = np.isfinite(pctr)
    safe_pctr = np.where(finite_pctr, pctr, 0.0).astype(np.float64)
    item_pctr_sums = np.bincount(item_codes, weights=safe_pctr)
    item_pctr_cnts = np.bincount(item_codes, weights=finite_pctr.astype(np.float64))

    other_cnt = item_pctr_cnts[item_codes] - finite_pctr.astype(np.float64)
    other_sum = item_pctr_sums[item_codes] - safe_pctr
    has_other = other_cnt > 0.0
    item_loo_mean_pctr = np.where(
        has_other,
        other_sum / np.where(has_other, other_cnt, 1.0),
        np.nan,
    ).astype(np.float32)
    pctr_minus_item_mean = np.where(
        has_other & finite_pctr,
        pctr - item_loo_mean_pctr,
        np.nan,
    ).astype(np.float32)
    pctr_ratio_item_mean = np.where(
        has_other & finite_pctr,
        pctr / (item_loo_mean_pctr + np.float32(1e-4)),
        np.nan,
    ).astype(np.float32)
    del item_pctr_sums, item_pctr_cnts, safe_pctr

    # Leave-one-out item positive log_price (detects price drops/anomalies on repeated items)
    valid_lp = (~is_zero) & np.isfinite(lp)
    safe_lp = np.where(valid_lp, lp, 0.0).astype(np.float64)
    item_lp_sums = np.bincount(item_codes, weights=safe_lp)
    item_lp_cnts = np.bincount(item_codes, weights=valid_lp.astype(np.float64))
    other_lp_cnt = item_lp_cnts[item_codes] - valid_lp.astype(np.float64)
    other_lp_sum = item_lp_sums[item_codes] - safe_lp
    has_other_lp = other_lp_cnt > 0.0
    item_loo_mean_lp = np.where(
        has_other_lp,
        other_lp_sum / np.where(has_other_lp, other_lp_cnt, 1.0),
        np.nan,
    ).astype(np.float32)
    log_price_minus_item_mean = np.where(
        has_other_lp & valid_lp,
        lp - item_loo_mean_lp,
        np.nan,
    ).astype(np.float32)
    del item_codes, item_lp_sums, item_lp_cnts, safe_lp

    # Category and smoothed (category, location_id) baselines
    pos_lp = np.where(is_zero, np.nan, lp).astype(np.float32)
    valid_pos = pos_lp[np.isfinite(pos_lp)]
    global_med_lp = np.float32(np.median(valid_pos)) if valid_pos.size > 0 else np.float32(np.nan)

    tmp = pd.DataFrame({
        "cat": cat,
        "loc": loc,
        "pos_lp": pos_lp,
        "la": np.where(np.isfinite(age), la, np.nan).astype(np.float32),
        "pctr": np.where(finite_pctr, pctr, np.nan).astype(np.float32),
    })

    cat_grp = tmp.groupby("cat", sort=False)
    cat_med_lp_raw = cat_grp["pos_lp"].transform("median").to_numpy(dtype=np.float32)
    cat_med_lp = np.where(np.isfinite(cat_med_lp_raw), cat_med_lp_raw, global_med_lp)
    cat_std_lp = cat_grp["pos_lp"].transform("std").fillna(1.0).to_numpy(dtype=np.float32)
    cat_med_age = cat_grp["la"].transform("median").to_numpy(dtype=np.float32)
    cat_mean_pctr = cat_grp["pctr"].transform("mean").to_numpy(dtype=np.float32)

    cl_grp = tmp.groupby(["cat", "loc"], sort=False)
    cl_cnt = cl_grp["pos_lp"].transform("count").to_numpy(dtype=np.float32)
    cl_med_lp_raw = cl_grp["pos_lp"].transform("median").to_numpy(dtype=np.float32)
    cl_med_lp = np.where((cl_cnt > 0.0) & np.isfinite(cl_med_lp_raw), cl_med_lp_raw, cat_med_lp)
    weight = cl_cnt / (cl_cnt + np.float32(25.0))
    blended_cl_med = weight * cl_med_lp + (np.float32(1.0) - weight) * cat_med_lp
    del tmp

    new_cols: Dict[str, np.ndarray] = {
        "item_log_imp_rate": np.concatenate([tr_rate, te_rate]),
        "item_log_imp_diff_search": np.concatenate([tr_diff_s, te_diff_s]),
        "item_imp_pct_rank": np.concatenate([tr_rank_s, te_rank_s]),
        "item_loo_mean_pctr": item_loo_mean_pctr,
        "pctr_minus_item_mean": pctr_minus_item_mean,
        "pctr_ratio_item_mean": pctr_ratio_item_mean,
        "log_price_minus_item_mean": log_price_minus_item_mean,
        "log_price_vs_cat_median": np.where(is_zero, np.nan, lp - cat_med_lp).astype(np.float32),
        "log_price_cat_z": np.where(is_zero, np.nan, (lp - cat_med_lp) / (cat_std_lp + np.float32(1e-4))).astype(np.float32),
        "log_age_vs_cat_median": np.where(np.isfinite(age), la - cat_med_age, np.nan).astype(np.float32),
        "pctr_vs_cat_mean": np.where(finite_pctr, pctr - cat_mean_pctr, np.nan).astype(np.float32),
        "log_price_vs_catloc_median": np.where(is_zero, np.nan, lp - blended_cl_med).astype(np.float32),
    }

    tr_extra = {}
    te_extra = {}
    for name, arr in new_cols.items():
        assert len(arr) == n_tot
        tr_extra[name] = arr[:n_tr]
        te_extra[name] = arr[n_tr:]

    return tr_extra, te_extra


def add_transductive_features(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Compute target-free aggregate features across train and test without fragmenting DataFrames."""
    tr_extra, te_extra = compute_transductive_arrays(train_raw, test_raw)
    added_names = list(tr_extra.keys())
    X_train_out = pd.concat([X_train, pd.DataFrame(tr_extra, index=X_train.index)], axis=1)
    X_test_out = pd.concat([X_test, pd.DataFrame(te_extra, index=X_test.index)], axis=1)
    return X_train_out, X_test_out, added_names
