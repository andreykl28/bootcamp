"""Leak-free transductive item/category/location aggregates across train and test."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def add_transductive_features(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> List[str]:
    """Compute target-free aggregate features across train + test and append in-place.

    Uses only feature columns (item_id, category, location_id, price, item_age_days, pctr).
    Never touches `target`.
    """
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

    lp = np.log1p(np.clip(price, 0.0, None)).astype(np.float32)
    is_zero = price <= 0
    la = np.log1p(np.clip(age, 0.0, None)).astype(np.float32)

    # 1. Fast bincount item-level aggregates (frequency & pctr consistency)
    item_series = pd.concat([train_raw["item_id"], test_raw["item_id"]], axis=0, ignore_index=True)
    item_codes = pd.factorize(item_series, sort=False)[0]
    del item_series

    item_counts = np.bincount(item_codes).astype(np.float32)
    item_pctr_sums = np.bincount(item_codes, weights=pctr.astype(np.float64)).astype(np.float32)
    item_imp_cnt = item_counts[item_codes]
    item_mean_pctr = (item_pctr_sums[item_codes] / np.maximum(item_imp_cnt, 1.0)).astype(np.float32)
    del item_codes, item_counts, item_pctr_sums

    # 2. Category-level normalization
    tmp = pd.DataFrame({
        "cat": cat,
        "loc": loc,
        "pos_lp": np.where(is_zero, np.nan, lp).astype(np.float32),
        "la": la,
        "pctr": pctr,
    })

    cat_grp = tmp.groupby("cat", sort=False)
    cat_med_lp = cat_grp["pos_lp"].transform("median").to_numpy(dtype=np.float32)
    cat_std_lp = cat_grp["pos_lp"].transform("std").fillna(1.0).to_numpy(dtype=np.float32)
    cat_med_age = cat_grp["la"].transform("median").to_numpy(dtype=np.float32)
    cat_mean_pctr = cat_grp["pctr"].transform("mean").to_numpy(dtype=np.float32)

    # 3. (category, location_id) price normalization with Bayesian smoothing toward category median
    cl_grp = tmp.groupby(["cat", "loc"], sort=False)
    cl_cnt = cl_grp["pos_lp"].transform("count").to_numpy(dtype=np.float32)
    cl_med_lp = cl_grp["pos_lp"].transform("median").fillna(0.0).to_numpy(dtype=np.float32)
    weight = cl_cnt / (cl_cnt + np.float32(25.0))
    blended_cl_med = weight * cl_med_lp + (np.float32(1.0) - weight) * cat_med_lp
    del tmp

    new_cols = {
        "item_log_imp_count": np.log1p(item_imp_cnt).astype(np.float32),
        "item_mean_pctr": item_mean_pctr,
        "pctr_minus_item_mean": (pctr - item_mean_pctr).astype(np.float32),
        "log_price_vs_cat_median": np.where(is_zero, np.nan, lp - cat_med_lp).astype(np.float32),
        "log_price_cat_z": np.where(is_zero, np.nan, (lp - cat_med_lp) / (cat_std_lp + np.float32(1e-4))).astype(np.float32),
        "log_age_vs_cat_median": (la - cat_med_age).astype(np.float32),
        "pctr_vs_cat_mean": (pctr - cat_mean_pctr).astype(np.float32),
        "log_price_vs_catloc_median": np.where(is_zero, np.nan, lp - blended_cl_med).astype(np.float32),
    }

    added_names = list(new_cols.keys())
    for name, arr in new_cols.items():
        assert len(arr) == n_tot
        X_train[name] = arr[:n_tr]
        X_test[name] = arr[n_tr:]

    return added_names
