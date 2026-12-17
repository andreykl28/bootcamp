"""Baseline LightGBM LambdaRank training, validation, and submission packing."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import List

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import build_features, load_raw_dataframe
from src.metrics import compute_ndcg_at_10_grouped_numpy
from src.ranking_utils import (
    apply_categorical_dtypes,
    filter_positive_mask,
    fit_categorical_dtypes,
    get_group_sizes,
    save_and_pack_submission,
)


def train_lgb_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    grp_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    grp_va: np.ndarray,
    cat_cols: List[str],
    seed: int = 42,
) -> lgb.LGBMRanker:
    """Train LightGBM LambdaRank with linear NDCG gain [0, 1, 2, 3]."""
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[10],
        label_gain=[0, 1, 2, 3],
        n_estimators=2500,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        group=grp_tr,
        eval_set=[(X_va, y_va)],
        eval_group=[grp_va],
        eval_at=[10],
        categorical_feature=cat_cols,
        callbacks=[
            lgb.early_stopping(stopping_rounds=100, verbose=True),
            lgb.log_evaluation(period=50),
        ],
    )
    return model


def run_pipeline(data_dir: Path, out_dir: Path, mode: str = "holdout", skip_text: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[1/5] Loading train.csv.gz from {data_dir}...")
    train_df = load_raw_dataframe(str(data_dir / "train.csv.gz"), is_train=True)
    print(f"  Loaded train: {train_df.shape} in {time.time() - t0:.1f}s")

    print("[2/5] Building train features...")
    t1 = time.time()
    X_train_all, feature_cols = build_features(train_df, add_text_features=not skip_text)
    cat_cols = ["category", "location_id"]
    cat_dtypes = fit_categorical_dtypes(X_train_all, cat_cols)
    y_all = train_df["target"].to_numpy(dtype=np.int8)
    days_all = train_df["day"].to_numpy(dtype=np.int16)
    meta_train = train_df[["search_id", "item_id", "day", "pctr"]].copy()
    del train_df
    gc.collect()
    print(f"  Built {len(feature_cols)} features in {time.time() - t1:.1f}s")

    pos_mask_all = filter_positive_mask(meta_train["search_id"], y_all)

    val_mask = days_all == 4
    val_meta = meta_train.loc[val_mask].reset_index(drop=True)
    val_grp = get_group_sizes(val_meta["search_id"])
    pctr_ndcg, n_pos_val = compute_ndcg_at_10_grouped_numpy(
        val_grp,
        val_meta["item_id"].to_numpy(),
        y_all[val_mask],
        val_meta["pctr"].to_numpy(),
    )
    print(f"  [Day 4 Val] pctr baseline NDCG@10 = {pctr_ndcg:.6f} ({n_pos_val} pos searches)")

    models = []
    if mode == "holdout":
        tr_m = ~val_mask
        pos_tr_m = tr_m & pos_mask_all
        pos_va_m = val_mask & pos_mask_all
        grp_tr_pos = get_group_sizes(meta_train.loc[pos_tr_m, "search_id"])
        grp_va_pos = get_group_sizes(meta_train.loc[pos_va_m, "search_id"])
        print(f"[3/5] Training holdout (days 0-3 -> day 4): train_pos={int(pos_tr_m.sum()):,}, val_pos={int(pos_va_m.sum()):,}")
        model = train_lgb_fold(
            X_train_all.loc[pos_tr_m], y_all[pos_tr_m], grp_tr_pos,
            X_train_all.loc[pos_va_m], y_all[pos_va_m], grp_va_pos,
            cat_cols, seed=42,
        )
        val_preds = model.predict(X_train_all.loc[val_mask])
        exact_ndcg, _ = compute_ndcg_at_10_grouped_numpy(
            val_grp,
            val_meta["item_id"].to_numpy(),
            y_all[val_mask],
            val_preds,
        )
        print(f"  >>> [Day 4 Val] LightGBM LambdaRank exact NDCG@10 = {exact_ndcg:.6f} (delta vs pctr: {exact_ndcg - pctr_ndcg:+.6f})")
        models.append(model)
    elif mode == "cv5":
        oof_preds = np.zeros(len(meta_train), dtype=np.float64)
        for fold_day in range(5):
            va_m = days_all == fold_day
            tr_m = ~va_m
            pos_tr_m = tr_m & pos_mask_all
            pos_va_m = va_m & pos_mask_all
            grp_tr_pos = get_group_sizes(meta_train.loc[pos_tr_m, "search_id"])
            grp_va_pos = get_group_sizes(meta_train.loc[pos_va_m, "search_id"])
            print(f"[3/5] Fold day={fold_day}: train_pos={int(pos_tr_m.sum()):,}, val_pos={int(pos_va_m.sum()):,}")
            model = train_lgb_fold(
                X_train_all.loc[pos_tr_m], y_all[pos_tr_m], grp_tr_pos,
                X_train_all.loc[pos_va_m], y_all[pos_va_m], grp_va_pos,
                cat_cols, seed=42 + fold_day,
            )
            fold_preds = model.predict(X_train_all.loc[va_m])
            oof_preds[va_m] = fold_preds

            va_meta_f = meta_train.loc[va_m].reset_index(drop=True)
            f_ndcg, _ = compute_ndcg_at_10_grouped_numpy(
                get_group_sizes(va_meta_f["search_id"]),
                va_meta_f["item_id"].to_numpy(),
                y_all[va_m],
                fold_preds,
            )
            print(f"  Fold day={fold_day} exact NDCG@10 = {f_ndcg:.6f}")
            models.append(model)

        all_grp = get_group_sizes(meta_train["search_id"])
        oof_ndcg, n_pos_all = compute_ndcg_at_10_grouped_numpy(
            all_grp,
            meta_train["item_id"].to_numpy(),
            y_all,
            oof_preds,
        )
        print(f"  >>> [5-Fold LODO OOF] Exact NDCG@10 = {oof_ndcg:.6f} ({n_pos_all} pos searches)")
    else:
        raise ValueError(f"Unknown mode: {mode}")

    imp = pd.Series(
        np.mean([m.booster_.feature_importance(importance_type="gain") for m in models], axis=0),
        index=feature_cols,
    ).sort_values(ascending=False)
    print("\nTop 20 features by gain:")
    print(imp.head(20).to_string())

    del X_train_all, meta_train
    gc.collect()

    print("\n[4/5] Loading test.csv.gz and predicting...")
    test_df = load_raw_dataframe(str(data_dir / "test.csv.gz"), is_train=False)
    X_test, _ = build_features(test_df, add_text_features=not skip_text)
    apply_categorical_dtypes(X_test, cat_dtypes)

    test_preds = np.mean([m.predict(X_test) for m in models], axis=0)
    print("[5/5] Packing submission with pack_submission.py...")
    packed_txt = save_and_pack_submission(
        test_df["search_id"],
        test_df["item_id"],
        test_preds,
        data_dir=data_dir,
        out_dir=out_dir,
    )
    print(f"Done in {time.time() - t0:.1f}s! Packed file ready at: {packed_txt}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/baseline_lgb"))
    parser.add_argument("--mode", choices=["holdout", "cv5"], default="holdout")
    parser.add_argument("--skip-text", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.out_dir, mode=args.mode, skip_text=args.skip_text)


if __name__ == "__main__":
    main()
