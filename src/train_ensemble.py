"""Multi-family Learning-to-Rank + Expected-Gain ensemble training and Stepik packing."""

from __future__ import annotations

import argparse
import gc
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import build_features, load_raw_dataframe
from src.metrics import compute_ndcg_at_10_grouped_numpy
from src.transductive import add_transductive_features


def get_group_sizes(search_ids: pd.Series) -> np.ndarray:
    codes = pd.factorize(search_ids, sort=False)[0]
    return np.bincount(codes)


def filter_positive_mask(search_ids: pd.Series, y: np.ndarray) -> np.ndarray:
    sid_codes = pd.factorize(search_ids, sort=False)[0]
    has_pos = np.bincount(sid_codes, weights=(y > 0).astype(np.int32)) > 0
    return has_pos[sid_codes]


def add_embedding_features(
    emb_dir: Path,
    train_sids: pd.Series,
    test_sids: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> List[str]:
    """Load precomputed T4 embedding cosines and add within-search relative features."""
    tr_path = emb_dir / "train_emb.npz"
    te_path = emb_dir / "test_emb.npz"
    if not (tr_path.exists() and te_path.exists()):
        print(f"  [Embeddings] Not found in {emb_dir}, skipping semantic features.")
        return []

    tr_emb = np.load(tr_path)
    te_emb = np.load(te_path)
    cols = list(tr_emb.files)

    for df_x, sids, data in [(X_train, train_sids, tr_emb), (X_test, test_sids, te_emb)]:
        sid_key = pd.Series(pd.factorize(sids, sort=False)[0], index=df_x.index)
        for c in cols:
            vals = data[c].astype(np.float32)
            df_x[c] = vals
            g = df_x[c].groupby(sid_key, sort=False)
            mean = g.transform("mean").to_numpy(dtype=np.float32)
            df_x[f"{c}_diff_mean"] = (vals - mean).astype(np.float32)
            df_x[f"{c}_pct_rank"] = g.rank(pct=True, method="average").to_numpy(dtype=np.float32)

    added = []
    for c in cols:
        added.extend([c, f"{c}_diff_mean", f"{c}_pct_rank"])
    print(f"  [Embeddings] Added {len(added)} semantic features from {emb_dir}.")
    return added


def within_search_zscore(scores: np.ndarray, sid_codes: np.ndarray) -> np.ndarray:
    """Normalize scores inside each search_id to mean=0, std=1 for scale-invariant blending."""
    s = pd.Series(scores, dtype=np.float64)
    g = s.groupby(sid_codes, sort=False)
    mean = g.transform("mean").to_numpy(dtype=np.float64)
    std = g.transform("std").fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(std > 1e-8, (scores - mean) / (std + 1e-8), 0.0)


def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _set_cat_dtype(X: pd.DataFrame, cat_cols: List[str], mode: str) -> None:
    for c in cat_cols:
        if mode == "category":
            X[c] = X[c].astype("category")
        elif mode == "int32":
            X[c] = X[c].astype(np.int32)


def train_lgb_rank_fold(X_tr, y_tr, grp_tr, X_va, y_va, grp_va, cat_cols, seed=42):
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[10],
        label_gain=[0, 1, 2, 3],
        n_estimators=3000,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(
        X_tr, y_tr, group=grp_tr,
        eval_set=[(X_va, y_va)], eval_group=[grp_va], eval_at=[10],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(200)],
    )
    return model


def train_xgb_rank_fold(X_tr, y_tr, grp_tr, X_va, y_va, grp_va, use_gpu: bool, seed=42):
    import xgboost as xgb
    model = xgb.XGBRanker(
        objective="rank:ndcg",
        lambdarank_pair_method="topk",
        lambdarank_num_pair_per_sample=10,
        ndcg_exp_gain=False,
        eval_metric="ndcg@10",
        n_estimators=3000,
        learning_rate=0.04,
        max_depth=7,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
        enable_categorical=True,
        early_stopping_rounds=120,
        random_state=seed,
    )
    model.fit(
        X_tr, y_tr, group=grp_tr,
        eval_set=[(X_va, y_va)], eval_group=[grp_va],
        verbose=200,
    )
    return model


def train_cb_rank_fold(X_tr, y_tr, sid_tr, X_va, y_va, sid_va, cat_cols, use_gpu: bool, seed=42):
    from catboost import CatBoostRanker, Pool
    tr_pool = Pool(data=X_tr, label=y_tr.astype(np.float32), group_id=sid_tr, cat_features=cat_cols)
    va_pool = Pool(data=X_va, label=y_va.astype(np.float32), group_id=sid_va, cat_features=cat_cols)
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        eval_metric="NDCG:top=10;type=Base",
        iterations=3500,
        learning_rate=0.05,
        depth=7,
        l2_leaf_reg=6.0,
        task_type="GPU" if use_gpu else "CPU",
        random_seed=seed,
        early_stopping_rounds=150,
        verbose=300,
    )
    model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    return model


def train_lgb_egain_fold(X_tr, y_tr, X_va, y_va, cat_cols, seed=42):
    """Train P(target >= 1) and P(target == 3) on ALL rows; expected gain = P(>=1) + 2*P(==3)."""
    y_tr_ge1 = (y_tr >= 1).astype(np.int8)
    y_va_ge1 = (y_va >= 1).astype(np.int8)
    m_ge1 = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=2000,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=-1,
    )
    m_ge1.fit(
        X_tr, y_tr_ge1,
        eval_set=[(X_va, y_va_ge1)],
        eval_metric="binary_logloss",
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(300)],
    )

    y_tr_eq3 = (y_tr == 3).astype(np.int8)
    y_va_eq3 = (y_va == 3).astype(np.int8)
    m_eq3 = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=120,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=seed + 100,
        n_jobs=-1,
    )
    m_eq3.fit(
        X_tr, y_tr_eq3,
        eval_set=[(X_va, y_va_eq3)],
        eval_metric="binary_logloss",
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(300)],
    )
    return m_ge1, m_eq3


def optimize_blend_weights(
    oof_norm: Dict[str, np.ndarray],
    val_mask: np.ndarray,
    val_grp: np.ndarray,
    val_items: np.ndarray,
    val_y: np.ndarray,
    seed: int = 42,
) -> Dict[str, float]:
    """Random Dirichlet search for optimal z-scored ensemble weights on exact NDCG@10."""
    names = list(oof_norm.keys())
    if len(names) == 1:
        return {names[0]: 1.0}

    rng = np.random.default_rng(seed)
    mats = np.vstack([oof_norm[k][val_mask] for k in names])  # (M, N_val)

    best_w = np.ones(len(names), dtype=np.float64) / len(names)
    best_score, _ = compute_ndcg_at_10_grouped_numpy(val_grp, val_items, val_y, best_w @ mats)

    # Also test each single model and pairwise + 600 random simplex weights
    candidates = [np.eye(len(names))[i] for i in range(len(names))]
    candidates.extend(rng.dirichlet(np.ones(len(names)), size=400))
    for w in candidates:
        pred = w @ mats
        sc, _ = compute_ndcg_at_10_grouped_numpy(val_grp, val_items, val_y, pred)
        if sc > best_score:
            best_score = sc
            best_w = w

    print(f"  [Blend] Best OOF NDCG@10 = {best_score:.6f} with weights: " +
          ", ".join(f"{n}={w:.3f}" for n, w in zip(names, best_w)))
    return {n: float(w) for n, w in zip(names, best_w)}


def run_ensemble(
    data_dir: Path,
    out_dir: Path,
    emb_dir: Optional[Path] = None,
    cv_mode: str = "lodo5",
    model_names: List[str] = ("lgb_rank", "xgb_rank", "cb_rank", "lgb_egain"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    use_gpu = _has_cuda()
    print(f"Running ensemble pipeline: models={model_names}, cv={cv_mode}, cuda={use_gpu}")

    train_raw = load_raw_dataframe(str(data_dir / "train.csv.gz"), is_train=True)
    test_raw = load_raw_dataframe(str(data_dir / "test.csv.gz"), is_train=False)

    X_train, _ = build_features(train_raw, add_text_features=True)
    X_test, _ = build_features(test_raw, add_text_features=True)

    add_transductive_features(train_raw, test_raw, X_train, X_test)
    if emb_dir is not None:
        add_embedding_features(emb_dir, train_raw["search_id"], test_raw["search_id"], X_train, X_test)

    y_all = train_raw["target"].to_numpy(dtype=np.int8)
    days_all = train_raw["day"].to_numpy(dtype=np.int16)
    pctr_all = train_raw["pctr"].to_numpy(dtype=np.float32)
    tr_sids = train_raw["search_id"]
    tr_iids = train_raw["item_id"].to_numpy()
    te_sids = test_raw["search_id"]
    te_iids = test_raw["item_id"]

    tr_sid_codes = pd.factorize(tr_sids, sort=False)[0]
    te_sid_codes = pd.factorize(te_sids, sort=False)[0]
    pos_mask_all = filter_positive_mask(tr_sids, y_all)
    del train_raw, test_raw
    gc.collect()

    cat_cols = ["category", "location_id"]

    folds = [4] if cv_mode == "holdout" else [0, 1, 2, 3, 4]
    oof_preds: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=np.float64) for m in model_names}
    test_preds: Dict[str, np.ndarray] = {m: np.zeros(len(te_sids), dtype=np.float64) for m in model_names}

    for fold_idx, val_day in enumerate(folds):
        va_m = days_all == val_day
        tr_m = ~va_m
        pos_tr_m = tr_m & pos_mask_all
        pos_va_m = va_m & pos_mask_all

        grp_tr_pos = get_group_sizes(tr_sids.loc[pos_tr_m])
        grp_va_pos = get_group_sizes(tr_sids.loc[pos_va_m])
        print(f"\n=== Fold {fold_idx + 1}/{len(folds)} (val_day={val_day}) ===")

        if any(m in model_names for m in ("lgb_rank", "xgb_rank", "lgb_egain")):
            _set_cat_dtype(X_train, cat_cols, "category")
            _set_cat_dtype(X_test, cat_cols, "category")

        if "lgb_rank" in model_names:
            m = train_lgb_rank_fold(
                X_train.loc[pos_tr_m], y_all[pos_tr_m], grp_tr_pos,
                X_train.loc[pos_va_m], y_all[pos_va_m], grp_va_pos,
                cat_cols, seed=42 + fold_idx,
            )
            oof_preds["lgb_rank"][va_m] = m.predict(X_train.loc[va_m])
            test_preds["lgb_rank"] += m.predict(X_test) / len(folds)
            del m

        if "xgb_rank" in model_names:
            m = train_xgb_rank_fold(
                X_train.loc[pos_tr_m], y_all[pos_tr_m], grp_tr_pos,
                X_train.loc[pos_va_m], y_all[pos_va_m], grp_va_pos,
                use_gpu=use_gpu, seed=142 + fold_idx,
            )
            oof_preds["xgb_rank"][va_m] = m.predict(X_train.loc[va_m])
            test_preds["xgb_rank"] += m.predict(X_test) / len(folds)
            del m

        if "lgb_egain" in model_names:
            m1, m3 = train_lgb_egain_fold(
                X_train.loc[tr_m], y_all[tr_m],
                X_train.loc[va_m], y_all[va_m],
                cat_cols, seed=342 + fold_idx,
            )
            va_eg = m1.predict_proba(X_train.loc[va_m])[:, 1] + 2.0 * m3.predict_proba(X_train.loc[va_m])[:, 1]
            te_eg = m1.predict_proba(X_test)[:, 1] + 2.0 * m3.predict_proba(X_test)[:, 1]
            oof_preds["lgb_egain"][va_m] = va_eg
            test_preds["lgb_egain"] += te_eg / len(folds)
            del m1, m3

        if "cb_rank" in model_names:
            _set_cat_dtype(X_train, cat_cols, "int32")
            _set_cat_dtype(X_test, cat_cols, "int32")
            m = train_cb_rank_fold(
                X_train.loc[pos_tr_m], y_all[pos_tr_m], tr_sid_codes[pos_tr_m],
                X_train.loc[pos_va_m], y_all[pos_va_m], tr_sid_codes[pos_va_m],
                cat_cols, use_gpu=use_gpu, seed=242 + fold_idx,
            )
            oof_preds["cb_rank"][va_m] = m.predict(X_train.loc[va_m])
            test_preds["cb_rank"] += m.predict(X_test) / len(folds)
            del m

        gc.collect()

    # Evaluate individual models and optimize z-scored blend
    eval_mask = np.ones(len(y_all), dtype=bool) if cv_mode == "lodo5" else (days_all == 4)
    eval_grp = get_group_sizes(tr_sids.loc[eval_mask])
    eval_items = tr_iids[eval_mask]
    eval_y = y_all[eval_mask]

    pctr_sc, _ = compute_ndcg_at_10_grouped_numpy(eval_grp, eval_items, eval_y, pctr_all[eval_mask])
    print(f"\n=== OOF Evaluation (pctr baseline = {pctr_sc:.6f}) ===")
    oof_norm: Dict[str, np.ndarray] = {}
    test_norm: Dict[str, np.ndarray] = {}
    for name in model_names:
        raw_sc, n_pos = compute_ndcg_at_10_grouped_numpy(eval_grp, eval_items, eval_y, oof_preds[name][eval_mask])
        print(f"  {name:12s}: NDCG@10 = {raw_sc:.6f} (delta={raw_sc - pctr_sc:+.6f}, {n_pos} pos searches)")
        oof_norm[name] = within_search_zscore(oof_preds[name], tr_sid_codes)
        test_norm[name] = within_search_zscore(test_preds[name], te_sid_codes)

    weights = optimize_blend_weights(oof_norm, eval_mask, eval_grp, eval_items, eval_y)
    oof_blend = sum(w * oof_norm[n] for n, w in weights.items())
    for d in folds:
        dm = days_all == d
        d_grp = get_group_sizes(tr_sids.loc[dm])
        d_pctr, _ = compute_ndcg_at_10_grouped_numpy(d_grp, tr_iids[dm], y_all[dm], pctr_all[dm])
        d_ens, _ = compute_ndcg_at_10_grouped_numpy(d_grp, tr_iids[dm], y_all[dm], oof_blend[dm])
        print(f"  [Day {d}] pctr={d_pctr:.6f} -> ensemble={d_ens:.6f} ({d_ens - d_pctr:+.6f})")

    # Save raw OOF and test predictions for post-processing experiments
    np.savez_compressed(out_dir / "oof_preds.npz", **{f"{k}": v for k, v in oof_preds.items()})
    np.savez_compressed(out_dir / "test_preds.npz", **{f"{k}": v for k, v in test_preds.items()})

    final_test = np.zeros(len(te_sids), dtype=np.float64)
    for name, w in weights.items():
        final_test += w * test_norm[name]

    sub_csv = out_dir / "submission.csv"
    pd.DataFrame({
        "search_id": te_sids,
        "item_id": te_iids,
        "score": final_test,
    }).to_csv(sub_csv, index=False)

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
    print(f"Finished ensemble in {time.time() - t0:.1f}s -> {packed_txt}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ensemble"))
    parser.add_argument("--emb-dir", type=Path, default=None)
    parser.add_argument("--cv", choices=["holdout", "lodo5"], default="lodo5")
    parser.add_argument("--models", type=str, default="lgb_rank,xgb_rank,cb_rank,lgb_egain")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    run_ensemble(args.data_dir, args.out_dir, emb_dir=args.emb_dir, cv_mode=args.cv, model_names=models)


if __name__ == "__main__":
    main()
