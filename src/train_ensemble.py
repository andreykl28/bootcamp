"""Multi-family Learning-to-Rank and Expected-Gain ensemble training and submission packing."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import build_features, load_raw_dataframe
from src.metrics import compute_ndcg_at_10_grouped_numpy
from src.ranking_utils import (
    apply_categorical_dtypes,
    ensure_contiguous_groups,
    filter_positive_mask,
    fit_categorical_dtypes,
    get_group_sizes,
    save_and_pack_submission,
    set_int_dtypes,
    within_search_zscore,
)
from src.transductive import add_transductive_features

VALID_MODELS = ("lgb_rank", "xgb_rank", "cb_rank", "cb_yeti", "xgb_egain", "lgb_egain")


def _add_within_search_stats(
    df_x: pd.DataFrame,
    sid_codes: np.ndarray,
    arrays: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Append columns and their within-search diff_mean / pct_rank in a single concat (no fragmentation)."""
    sid_key = pd.Series(sid_codes, index=df_x.index)
    extra: Dict[str, np.ndarray] = {}
    for col, vals in arrays.items():
        v = vals.astype(np.float32)
        extra[col] = v
        s = pd.Series(v, index=df_x.index)
        g = s.groupby(sid_key, sort=False)
        mean = g.transform("mean").to_numpy(dtype=np.float32)
        extra[f"{col}_diff_mean"] = (v - mean).astype(np.float32)
        extra[f"{col}_pct_rank"] = g.rank(pct=True, method="average", na_option="keep").to_numpy(dtype=np.float32)
    return pd.concat([df_x, pd.DataFrame(extra, index=df_x.index)], axis=1)


def add_embedding_features(
    emb_dirs: Sequence[Path],
    train_sid_codes: np.ndarray,
    test_sid_codes: np.ndarray,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Load one or more T4 embedding caches and add within-search relative features."""
    added: List[str] = []
    multi = len(emb_dirs) > 1
    for idx, emb_dir in enumerate(emb_dirs):
        tr_path = emb_dir / "train_emb.npz"
        te_path = emb_dir / "test_emb.npz"
        if not (tr_path.exists() and te_path.exists()):
            print(f"  [Embeddings] Not found in {emb_dir}, skipping.", flush=True)
            continue

        prefix = f"{emb_dir.name}_" if multi else ""
        with np.load(tr_path) as tr_emb, np.load(te_path) as te_emb:
            cols = list(tr_emb.files)
            tr_dict = {f"{prefix}{c}": tr_emb[c] for c in cols}
            te_dict = {f"{prefix}{c}": te_emb[c] for c in cols}

        X_train = _add_within_search_stats(X_train, train_sid_codes, tr_dict)
        X_test = _add_within_search_stats(X_test, test_sid_codes, te_dict)
        for c in tr_dict:
            added.extend([c, f"{c}_diff_mean", f"{c}_pct_rank"])
        print(f"  [Embeddings] Added {len(tr_dict) * 3} features from {emb_dir}.", flush=True)

    return X_train, X_test, added


def add_cross_encoder_features(
    ce_dir: Path,
    train_sid_codes: np.ndarray,
    test_sid_codes: np.ndarray,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Load precomputed Top-K Cross-Encoder OOF/test logits and add relative within-search features."""
    tr_path = ce_dir / "train_ce.npz"
    te_path = ce_dir / "test_ce.npz"
    if not (tr_path.exists() and te_path.exists()):
        print(f"  [CrossEncoder] Not found in {ce_dir}, skipping.", flush=True)
        return X_train, X_test, []

    with np.load(tr_path) as tr_ce, np.load(te_path) as te_ce:
        tr_score = tr_ce["ce_score"].astype(np.float32)
        tr_topk = tr_ce["ce_in_topk"].astype(np.float32)
        te_score = te_ce["ce_score"].astype(np.float32)
        te_topk = te_ce["ce_in_topk"].astype(np.float32)

    X_train = _add_within_search_stats(X_train, train_sid_codes, {"ce_score": tr_score})
    X_test = _add_within_search_stats(X_test, test_sid_codes, {"ce_score": te_score})

    tr_z = within_search_zscore(tr_score, train_sid_codes).astype(np.float32)
    te_z = within_search_zscore(te_score, test_sid_codes).astype(np.float32)
    tr_z = np.where(np.isfinite(tr_score), tr_z, np.nan).astype(np.float32)
    te_z = np.where(np.isfinite(te_score), te_z, np.nan).astype(np.float32)

    tr_extra = pd.DataFrame({
        "ce_in_topk": tr_topk,
        "ce_zscore": tr_z,
        "ce_minus_pctr_z": (tr_z - X_train["pctr_zscore"].to_numpy(dtype=np.float32)).astype(np.float32),
    }, index=X_train.index)
    te_extra = pd.DataFrame({
        "ce_in_topk": te_topk,
        "ce_zscore": te_z,
        "ce_minus_pctr_z": (te_z - X_test["pctr_zscore"].to_numpy(dtype=np.float32)).astype(np.float32),
    }, index=X_test.index)

    X_train = pd.concat([X_train, tr_extra], axis=1)
    X_test = pd.concat([X_test, te_extra], axis=1)
    added = ["ce_score", "ce_score_diff_mean", "ce_score_pct_rank", "ce_in_topk", "ce_zscore", "ce_minus_pctr_z"]
    print(f"  [CrossEncoder] Added {len(added)} features from {ce_dir}.", flush=True)
    return X_train, X_test, added


def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _clear_cuda_cache(use_gpu: bool) -> None:
    if not use_gpu:
        return
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def train_lgb_rank_fold(X_tr, y_tr, grp_tr, X_va, y_va, grp_va, cat_cols, seed: int = 42):
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[10],
        label_gain=[0, 1, 2, 3],
        n_estimators=3000,
        learning_rate=0.03,
        num_leaves=47,
        min_child_samples=120,
        cat_smooth=50.0,
        min_data_per_group=200,
        max_cat_threshold=32,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(
        X_tr, y_tr, group=grp_tr,
        eval_set=[(X_va, y_va)], eval_group=[grp_va], eval_at=[10],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(300)],
    )
    return model


def train_xgb_rank_fold(X_tr, y_tr, grp_tr, X_va, y_va, grp_va, use_gpu: bool, seed: int = 42):
    import xgboost as xgb

    model = xgb.XGBRanker(
        objective="rank:ndcg",
        lambdarank_pair_method="topk",
        lambdarank_num_pair_per_sample=10,
        ndcg_exp_gain=False,
        eval_metric="ndcg@10",
        n_estimators=3000,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=100,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=2.0,
        reg_lambda=10.0,
        max_cat_to_onehot=1,
        max_cat_threshold=16,
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
        enable_categorical=True,
        early_stopping_rounds=150,
        random_state=seed,
    )
    model.fit(
        X_tr, y_tr, group=grp_tr,
        eval_set=[(X_va, y_va)], eval_group=[grp_va],
        verbose=300,
    )
    return model


def train_cb_rank_fold(
    X_tr,
    y_tr,
    sid_tr,
    X_va,
    y_va,
    sid_va,
    cat_cols,
    use_gpu: bool,
    loss_function: str = "QuerySoftMax",
    seed: int = 42,
):
    from catboost import CatBoostRanker, Pool

    if (sid_tr.size > 1 and not np.all(sid_tr[1:] >= sid_tr[:-1])) or (
        sid_va.size > 1 and not np.all(sid_va[1:] >= sid_va[:-1])
    ):
        raise ValueError(f"CatBoost {loss_function} requires contiguous group_id blocks.")

    tr_pool = Pool(data=X_tr, label=y_tr.astype(np.float32), group_id=sid_tr, cat_features=cat_cols)
    va_pool = Pool(data=X_va, label=y_va.astype(np.float32), group_id=sid_va, cat_features=cat_cols)
    model = CatBoostRanker(
        loss_function=loss_function,
        eval_metric="NDCG:top=10;type=Base",
        iterations=3500,
        learning_rate=0.05,
        depth=7,
        l2_leaf_reg=6.0,
        metric_period=50,
        task_type="GPU" if use_gpu else "CPU",
        random_seed=seed,
        early_stopping_rounds=150,
        verbose=500,
    )
    model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    return model


def predict_xgb_egain_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_test: pd.DataFrame,
    use_gpu: bool,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast GPU XGBClassifier for P(target >= 1) + 2 * P(target == 3) across all rows."""
    import xgboost as xgb

    m_ge1 = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=2500,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=100,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=2.0,
        reg_lambda=10.0,
        max_cat_to_onehot=1,
        max_cat_threshold=16,
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
        enable_categorical=True,
        early_stopping_rounds=120,
        random_state=seed,
    )
    m_ge1.fit(
        X_tr, (y_tr >= 1).astype(np.int8),
        eval_set=[(X_va, (y_va >= 1).astype(np.int8))],
        verbose=500,
    )
    va_pred = m_ge1.predict_proba(X_va)[:, 1]
    te_pred = m_ge1.predict_proba(X_test)[:, 1]
    del m_ge1
    _clear_cuda_cache(use_gpu)
    gc.collect()

    m_eq3 = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=2000,
        learning_rate=0.025,
        max_depth=5,
        min_child_weight=120,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=3.0,
        reg_lambda=15.0,
        max_cat_to_onehot=1,
        max_cat_threshold=16,
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
        enable_categorical=True,
        early_stopping_rounds=120,
        random_state=seed + 100,
    )
    m_eq3.fit(
        X_tr, (y_tr == 3).astype(np.int8),
        eval_set=[(X_va, (y_va == 3).astype(np.int8))],
        verbose=500,
    )
    va_pred = va_pred + 2.0 * m_eq3.predict_proba(X_va)[:, 1]
    te_pred = te_pred + 2.0 * m_eq3.predict_proba(X_test)[:, 1]
    del m_eq3
    _clear_cuda_cache(use_gpu)
    gc.collect()
    return va_pred, te_pred


def predict_lgb_egain_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_test: pd.DataFrame,
    cat_cols: List[str],
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit P(target >= 1) and P(target == 3) sequentially on CPU; return expected gain."""
    m_ge1 = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=2000,
        learning_rate=0.04,
        num_leaves=47,
        min_child_samples=120,
        cat_smooth=50.0,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=seed,
        n_jobs=-1,
    )
    m_ge1.fit(
        X_tr, (y_tr >= 1).astype(np.int8),
        eval_set=[(X_va, (y_va >= 1).astype(np.int8))],
        eval_metric="binary_logloss",
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(400)],
    )
    va_pred = m_ge1.predict_proba(X_va)[:, 1]
    te_pred = m_ge1.predict_proba(X_test)[:, 1]
    del m_ge1
    gc.collect()

    m_eq3 = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=150,
        cat_smooth=50.0,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=3.0,
        reg_lambda=15.0,
        random_state=seed + 100,
        n_jobs=-1,
    )
    m_eq3.fit(
        X_tr, (y_tr == 3).astype(np.int8),
        eval_set=[(X_va, (y_va == 3).astype(np.int8))],
        eval_metric="binary_logloss",
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(400)],
    )
    va_pred = va_pred + 2.0 * m_eq3.predict_proba(X_va)[:, 1]
    te_pred = te_pred + 2.0 * m_eq3.predict_proba(X_test)[:, 1]
    del m_eq3
    gc.collect()
    return va_pred, te_pred


def _search_simplex_weights(
    mats: np.ndarray,
    pos_grp: np.ndarray,
    pos_items: np.ndarray,
    pos_y: np.ndarray,
    n_samples: int = 400,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    m = mats.shape[0]
    rng = np.random.default_rng(seed)
    candidates = [np.ones(m, dtype=np.float64) / m]
    candidates.extend([np.eye(m)[i] for i in range(m)])
    candidates.extend(rng.dirichlet(np.ones(m), size=n_samples))

    best_w = candidates[0]
    best_sc = -1.0
    for w in candidates:
        sc, _ = compute_ndcg_at_10_grouped_numpy(pos_grp, pos_items, pos_y, w @ mats)
        if sc > best_sc:
            best_sc = sc
            best_w = w
    return best_w, best_sc


def optimize_blend_weights(
    oof_norm: Dict[str, np.ndarray],
    eval_sids: pd.Series,
    eval_mask: np.ndarray,
    eval_items: np.ndarray,
    eval_y: np.ndarray,
    days_all: np.ndarray,
    folds: List[int],
    seed: int = 42,
) -> Dict[str, float]:
    """Optimize z-scored ensemble weights with nested LODO cross-check to prevent OOF weight overfitting."""
    names = list(oof_norm.keys())
    if len(names) == 1:
        return {names[0]: 1.0}

    pos_sub_mask = filter_positive_mask(eval_sids, eval_y)
    pos_sids = eval_sids.loc[pos_sub_mask].reset_index(drop=True)
    pos_grp = get_group_sizes(pos_sids)
    pos_items = eval_items[pos_sub_mask]
    pos_y = eval_y[pos_sub_mask]
    mats = np.vstack([oof_norm[k][eval_mask][pos_sub_mask] for k in names])

    if len(folds) == 5:
        pos_days = days_all[eval_mask][pos_sub_mask]
        nested_preds = np.zeros(len(pos_y), dtype=np.float64)
        fold_weights = []
        for idx, d in enumerate(folds):
            tr_m = pos_days != d
            va_m = pos_days == d
            tr_grp = get_group_sizes(pos_sids.loc[tr_m])
            w_d, _ = _search_simplex_weights(
                mats[:, tr_m], tr_grp, pos_items[tr_m], pos_y[tr_m], n_samples=350, seed=seed + idx
            )
            fold_weights.append(w_d)
            nested_preds[va_m] = w_d @ mats[:, va_m]

        nested_sc, _ = compute_ndcg_at_10_grouped_numpy(pos_grp, pos_items, pos_y, nested_preds)
        avg_w = np.mean(fold_weights, axis=0)
        avg_w = avg_w / avg_w.sum()
        print(
            f"  [Blend] Nested LODO OOF NDCG@10 = {nested_sc:.6f} | mean weights: "
            + ", ".join(f"{n}={w:.3f}" for n, w in zip(names, avg_w)),
            flush=True,
        )
        return {n: float(w) for n, w in zip(names, avg_w)}

    best_w, best_sc = _search_simplex_weights(mats, pos_grp, pos_items, pos_y, n_samples=400, seed=seed)
    print(
        f"  [Blend] Holdout OOF NDCG@10 = {best_sc:.6f} with weights: "
        + ", ".join(f"{n}={w:.3f}" for n, w in zip(names, best_w)),
        flush=True,
    )
    return {n: float(w) for n, w in zip(names, best_w)}


def run_ensemble(
    data_dir: Path,
    out_dir: Path,
    emb_dir: Optional[Path] = None,
    extra_emb_dirs: Sequence[Path] = (),
    ce_dir: Optional[Path] = None,
    cv_mode: str = "lodo5",
    model_names: Sequence[str] = ("lgb_rank", "xgb_rank", "cb_rank", "cb_yeti", "xgb_egain"),
    include_raw_history: bool = True,
) -> None:
    model_list = list(model_names)
    if not model_list:
        raise ValueError("model_names must not be empty.")
    invalid = [m for m in model_list if m not in VALID_MODELS]
    if invalid:
        raise ValueError(f"Unknown model_names: {invalid}. Valid options: {VALID_MODELS}")
    if cv_mode not in ("holdout", "lodo5"):
        raise ValueError(f"Unknown cv_mode: {cv_mode}")

    emb_dirs: List[Path] = []
    if emb_dir is not None:
        emb_dirs.append(emb_dir)
    for d in extra_emb_dirs:
        if d is not None and d not in emb_dirs:
            emb_dirs.append(d)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    use_gpu = _has_cuda()
    print(f"Running ensemble pipeline: models={model_list}, cv={cv_mode}, cuda={use_gpu}, raw_hist={include_raw_history}", flush=True)

    trans_cols = ["search_id", "item_id", "category", "location_id", "price", "item_age_days", "pctr"]

    train_raw = load_raw_dataframe(str(data_dir / "train.csv.gz"), is_train=True)
    X_train, _ = build_features(train_raw, add_text_features=True, include_raw_history=include_raw_history)
    y_all = train_raw["target"].to_numpy(dtype=np.int8)
    days_all = train_raw["day"].to_numpy(dtype=np.int16)
    pctr_all = train_raw["pctr"].to_numpy(dtype=np.float32)
    tr_sids = train_raw["search_id"]
    tr_iids = train_raw["item_id"].to_numpy()
    tr_meta = train_raw[trans_cols].copy()
    del train_raw
    gc.collect()

    test_raw = load_raw_dataframe(str(data_dir / "test.csv.gz"), is_train=False)
    X_test, _ = build_features(test_raw, add_text_features=True, include_raw_history=include_raw_history)
    te_sids = test_raw["search_id"]
    te_iids = test_raw["item_id"]
    te_meta = test_raw[trans_cols].copy()
    del test_raw
    gc.collect()

    X_train, X_test, _ = add_transductive_features(tr_meta, te_meta, X_train, X_test)
    del tr_meta, te_meta
    gc.collect()

    tr_sid_codes = ensure_contiguous_groups(tr_sids)
    te_sid_codes = ensure_contiguous_groups(te_sids)

    if emb_dirs:
        X_train, X_test, _ = add_embedding_features(emb_dirs, tr_sid_codes, te_sid_codes, X_train, X_test)
    if ce_dir is not None:
        X_train, X_test, _ = add_cross_encoder_features(ce_dir, tr_sid_codes, te_sid_codes, X_train, X_test)

    print(f"Feature matrix ready: X_train={X_train.shape}, X_test={X_test.shape} [{time.time() - t0:.1f}s]", flush=True)

    pos_mask_all = filter_positive_mask(tr_sids, y_all)
    cat_cols = ["category", "location_id"]
    cat_dtypes = fit_categorical_dtypes(X_train, cat_cols, X_test=X_test)
    cat_mode_active = True

    folds = [4] if cv_mode == "holdout" else [0, 1, 2, 3, 4]
    oof_preds: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=np.float64) for m in model_list}
    test_preds: Dict[str, np.ndarray] = {m: np.zeros(len(te_sids), dtype=np.float64) for m in model_list}

    need_cat_models = ("lgb_rank", "xgb_rank", "xgb_egain", "lgb_egain")
    need_int_models = ("cb_rank", "cb_yeti")

    for fold_idx, val_day in enumerate(folds):
        va_m = days_all == val_day
        tr_m = ~va_m
        pos_tr_m = tr_m & pos_mask_all
        pos_va_m = va_m & pos_mask_all

        grp_tr_pos = get_group_sizes(tr_sid_codes[pos_tr_m])
        grp_va_pos = get_group_sizes(tr_sid_codes[pos_va_m])
        print(f"\n=== Fold {fold_idx + 1}/{len(folds)} (val_day={val_day}) ===", flush=True)

        if any(m in model_list for m in need_cat_models) and not cat_mode_active:
            apply_categorical_dtypes(X_train, cat_dtypes)
            apply_categorical_dtypes(X_test, cat_dtypes)
            cat_mode_active = True

        if "lgb_rank" in model_list:
            mt = time.time()
            print("  -> Training lgb_rank...", flush=True)
            m = train_lgb_rank_fold(
                X_train.loc[pos_tr_m], y_all[pos_tr_m], grp_tr_pos,
                X_train.loc[pos_va_m], y_all[pos_va_m], grp_va_pos,
                cat_cols, seed=42 + fold_idx,
            )
            oof_preds["lgb_rank"][va_m] = m.predict(X_train.loc[va_m])
            test_preds["lgb_rank"] += m.predict(X_test) / len(folds)
            print(f"     lgb_rank best_iter={m.best_iteration_} [{time.time() - mt:.1f}s]", flush=True)
            del m
            gc.collect()

        if "xgb_rank" in model_list:
            mt = time.time()
            print("  -> Training xgb_rank...", flush=True)
            m = train_xgb_rank_fold(
                X_train.loc[pos_tr_m], y_all[pos_tr_m], grp_tr_pos,
                X_train.loc[pos_va_m], y_all[pos_va_m], grp_va_pos,
                use_gpu=use_gpu, seed=142 + fold_idx,
            )
            oof_preds["xgb_rank"][va_m] = m.predict(X_train.loc[va_m])
            test_preds["xgb_rank"] += m.predict(X_test) / len(folds)
            print(f"     xgb_rank best_iter={m.best_iteration} [{time.time() - mt:.1f}s]", flush=True)
            del m
            _clear_cuda_cache(use_gpu)
            gc.collect()

        if "xgb_egain" in model_list:
            mt = time.time()
            print("  -> Training xgb_egain (GPU)...", flush=True)
            va_eg, te_eg = predict_xgb_egain_fold(
                X_train.loc[tr_m], y_all[tr_m],
                X_train.loc[va_m], y_all[va_m],
                X_test, use_gpu=use_gpu, seed=342 + fold_idx,
            )
            oof_preds["xgb_egain"][va_m] = va_eg
            test_preds["xgb_egain"] += te_eg / len(folds)
            print(f"     xgb_egain done [{time.time() - mt:.1f}s]", flush=True)

        if "lgb_egain" in model_list:
            mt = time.time()
            print("  -> Training lgb_egain...", flush=True)
            va_eg, te_eg = predict_lgb_egain_fold(
                X_train.loc[tr_m], y_all[tr_m],
                X_train.loc[va_m], y_all[va_m],
                X_test, cat_cols, seed=342 + fold_idx,
            )
            oof_preds["lgb_egain"][va_m] = va_eg
            test_preds["lgb_egain"] += te_eg / len(folds)
            print(f"     lgb_egain done [{time.time() - mt:.1f}s]", flush=True)

        if any(m in model_list for m in need_int_models) and cat_mode_active:
            set_int_dtypes(X_train, cat_cols)
            set_int_dtypes(X_test, cat_cols)
            cat_mode_active = False

        if "cb_rank" in model_list:
            mt = time.time()
            print("  -> Training cb_rank (QuerySoftMax)...", flush=True)
            m = train_cb_rank_fold(
                X_train.loc[pos_tr_m], y_all[pos_tr_m], tr_sid_codes[pos_tr_m],
                X_train.loc[pos_va_m], y_all[pos_va_m], tr_sid_codes[pos_va_m],
                cat_cols, use_gpu=use_gpu, loss_function="QuerySoftMax", seed=242 + fold_idx,
            )
            oof_preds["cb_rank"][va_m] = m.predict(X_train.loc[va_m])
            test_preds["cb_rank"] += m.predict(X_test) / len(folds)
            print(f"     cb_rank best_iter={m.get_best_iteration()} [{time.time() - mt:.1f}s]", flush=True)
            del m
            _clear_cuda_cache(use_gpu)
            gc.collect()

        if "cb_yeti" in model_list:
            mt = time.time()
            print("  -> Training cb_yeti (YetiRank)...", flush=True)
            m = train_cb_rank_fold(
                X_train.loc[pos_tr_m], y_all[pos_tr_m], tr_sid_codes[pos_tr_m],
                X_train.loc[pos_va_m], y_all[pos_va_m], tr_sid_codes[pos_va_m],
                cat_cols, use_gpu=use_gpu, loss_function="YetiRank", seed=442 + fold_idx,
            )
            oof_preds["cb_yeti"][va_m] = m.predict(X_train.loc[va_m])
            test_preds["cb_yeti"] += m.predict(X_test) / len(folds)
            print(f"     cb_yeti best_iter={m.get_best_iteration()} [{time.time() - mt:.1f}s]", flush=True)
            del m
            _clear_cuda_cache(use_gpu)
            gc.collect()

    del X_train, X_test
    gc.collect()

    eval_mask = np.ones(len(y_all), dtype=bool) if cv_mode == "lodo5" else (days_all == 4)
    eval_sids = tr_sids.loc[eval_mask].reset_index(drop=True)
    eval_grp = get_group_sizes(eval_sids)
    eval_items = tr_iids[eval_mask]
    eval_y = y_all[eval_mask]

    pctr_sc, _ = compute_ndcg_at_10_grouped_numpy(eval_grp, eval_items, eval_y, pctr_all[eval_mask])
    print(f"\n=== OOF Evaluation (pctr baseline = {pctr_sc:.6f}) ===", flush=True)
    oof_norm: Dict[str, np.ndarray] = {}
    test_norm: Dict[str, np.ndarray] = {}
    for name in model_list:
        raw_sc, n_pos = compute_ndcg_at_10_grouped_numpy(eval_grp, eval_items, eval_y, oof_preds[name][eval_mask])
        print(f"  {name:12s}: NDCG@10 = {raw_sc:.6f} (delta={raw_sc - pctr_sc:+.6f}, {n_pos} pos searches)", flush=True)
        oof_norm[name] = within_search_zscore(oof_preds[name], tr_sid_codes)
        test_norm[name] = within_search_zscore(test_preds[name], te_sid_codes)

    weights = optimize_blend_weights(oof_norm, eval_sids, eval_mask, eval_items, eval_y, days_all, folds)
    oof_blend = np.zeros(len(y_all), dtype=np.float64)
    for name, w in weights.items():
        oof_blend += w * oof_norm[name]
    for d in folds:
        dm = days_all == d
        d_grp = get_group_sizes(tr_sid_codes[dm])
        d_pctr, _ = compute_ndcg_at_10_grouped_numpy(d_grp, tr_iids[dm], y_all[dm], pctr_all[dm])
        d_ens, _ = compute_ndcg_at_10_grouped_numpy(d_grp, tr_iids[dm], y_all[dm], oof_blend[dm])
        print(f"  [Day {d}] pctr={d_pctr:.6f} -> ensemble={d_ens:.6f} ({d_ens - d_pctr:+.6f})", flush=True)

    np.savez_compressed(out_dir / "oof_preds.npz", **oof_preds)
    np.savez_compressed(out_dir / "test_preds.npz", **test_preds)

    final_test = np.zeros(len(te_sids), dtype=np.float64)
    for name, w in weights.items():
        final_test += w * test_norm[name]

    packed_txt = save_and_pack_submission(
        te_sids,
        te_iids,
        final_test,
        data_dir=data_dir,
        out_dir=out_dir,
    )
    print(f"Finished ensemble in {time.time() - t0:.1f}s -> {packed_txt}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ensemble_v2"))
    parser.add_argument("--emb-dir", type=Path, default=None)
    parser.add_argument("--extra-emb-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--ce-dir", type=Path, default=None)
    parser.add_argument("--cv", choices=["holdout", "lodo5"], default="lodo5")
    parser.add_argument("--models", type=str, default="lgb_rank,xgb_rank,cb_rank,cb_yeti,xgb_egain")
    parser.add_argument("--no-raw-history", action="store_true")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    run_ensemble(
        args.data_dir,
        args.out_dir,
        emb_dir=args.emb_dir,
        extra_emb_dirs=args.extra_emb_dirs,
        ce_dir=args.ce_dir,
        cv_mode=args.cv,
        model_names=models,
        include_raw_history=not args.no_raw_history,
    )


if __name__ == "__main__":
    main()
