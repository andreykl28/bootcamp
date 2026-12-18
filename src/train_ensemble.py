"""Memory-safe multi-family Learning-to-Rank and Expected-Gain ensemble training and packing."""

from __future__ import annotations

import argparse
import gc
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import build_feature_arrays, load_raw_dataframe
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
from src.transductive import compute_transductive_arrays

VALID_MODELS = ("lgb_rank", "xgb_rank", "cb_rank", "cb_yeti", "xgb_egain", "lgb_egain")


def _build_within_search_stat_arrays(
    sid_codes: np.ndarray,
    arrays: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Compute column + within-search diff_mean and pct_rank as flat float32 arrays."""
    sid_key = pd.Series(sid_codes)
    out: Dict[str, np.ndarray] = {}
    for col, vals in arrays.items():
        v = vals.astype(np.float32)
        out[col] = v
        s = pd.Series(v)
        g = s.groupby(sid_key, sort=False)
        mean = g.transform("mean").to_numpy(dtype=np.float32)
        out[f"{col}_diff_mean"] = (v - mean).astype(np.float32)
        out[f"{col}_pct_rank"] = g.rank(pct=True, method="average", na_option="keep").to_numpy(dtype=np.float32)
    return out


def load_embedding_arrays(
    emb_dirs: Sequence[Path],
    train_sid_codes: np.ndarray,
    test_sid_codes: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Load one or more T4 embedding caches into flat train/test feature dicts."""
    tr_out: Dict[str, np.ndarray] = {}
    te_out: Dict[str, np.ndarray] = {}
    multi = len(emb_dirs) > 1
    for emb_dir in emb_dirs:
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

        tr_stats = _build_within_search_stat_arrays(train_sid_codes, tr_dict)
        te_stats = _build_within_search_stat_arrays(test_sid_codes, te_dict)
        tr_out.update(tr_stats)
        te_out.update(te_stats)
        print(f"  [Embeddings] Prepared {len(tr_stats)} features from {emb_dir}.", flush=True)

    return tr_out, te_out


def load_cross_encoder_arrays(
    ce_dir: Path,
    train_sid_codes: np.ndarray,
    test_sid_codes: np.ndarray,
    tr_pctr_z: np.ndarray,
    te_pctr_z: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Load Top-K Cross-Encoder OOF/test logits and derive within-search feature arrays."""
    tr_path = ce_dir / "train_ce.npz"
    te_path = ce_dir / "test_ce.npz"
    if not (tr_path.exists() and te_path.exists()):
        print(f"  [CrossEncoder] Not found in {ce_dir}, skipping.", flush=True)
        return {}, {}

    with np.load(tr_path) as tr_ce, np.load(te_path) as te_ce:
        tr_score = tr_ce["ce_score"].astype(np.float32)
        tr_topk = tr_ce["ce_in_topk"].astype(np.float32)
        te_score = te_ce["ce_score"].astype(np.float32)
        te_topk = te_ce["ce_in_topk"].astype(np.float32)

    tr_out = _build_within_search_stat_arrays(train_sid_codes, {"ce_score": tr_score})
    te_out = _build_within_search_stat_arrays(test_sid_codes, {"ce_score": te_score})

    tr_z = within_search_zscore(tr_score, train_sid_codes).astype(np.float32)
    te_z = within_search_zscore(te_score, test_sid_codes).astype(np.float32)
    tr_z = np.where(np.isfinite(tr_score), tr_z, np.nan).astype(np.float32)
    te_z = np.where(np.isfinite(te_score), te_z, np.nan).astype(np.float32)

    tr_out["ce_in_topk"] = tr_topk
    tr_out["ce_zscore"] = tr_z
    tr_out["ce_minus_pctr_z"] = (tr_z - tr_pctr_z).astype(np.float32)

    te_out["ce_in_topk"] = te_topk
    te_out["ce_zscore"] = te_z
    te_out["ce_minus_pctr_z"] = (te_z - te_pctr_z).astype(np.float32)

    print(f"  [CrossEncoder] Prepared {len(tr_out)} features from {ce_dir}.", flush=True)
    return tr_out, te_out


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


def train_xgb_egain_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    model_ge1_path: Path,
    model_eq3_path: Path,
    use_gpu: bool,
    seed: int = 42,
) -> np.ndarray:
    """Fast GPU XGBClassifier for P(target >= 1) + 2 * P(target == 3); saves models and returns val pred."""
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
    m_ge1.save_model(str(model_ge1_path))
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
    m_eq3.save_model(str(model_eq3_path))
    del m_eq3
    _clear_cuda_cache(use_gpu)
    gc.collect()
    return va_pred


def train_lgb_egain_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    cat_cols: List[str],
    model_ge1_path: Path,
    model_eq3_path: Path,
    seed: int = 42,
) -> np.ndarray:
    """Fit P(target >= 1) and P(target == 3) sequentially on CPU; save models and return val pred."""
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
    m_ge1.booster_.save_model(str(model_ge1_path))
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
    m_eq3.booster_.save_model(str(model_eq3_path))
    del m_eq3
    gc.collect()
    return va_pred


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


def _predict_saved_models_on_test(
    saved_models: Dict[str, List[Tuple[str, ...]]],
    X_test: pd.DataFrame,
    cat_cols: List[str],
    cat_dtypes: Dict[str, pd.CategoricalDtype],
    use_gpu: bool,
) -> Dict[str, np.ndarray]:
    """Predict all fold models on X_test after X_train has been freed from RAM."""
    import xgboost as xgb
    from catboost import CatBoostRanker

    n_te = len(X_test)
    test_preds: Dict[str, np.ndarray] = {name: np.zeros(n_te, dtype=np.float64) for name in saved_models}

    cat_active = True
    apply_categorical_dtypes(X_test, cat_dtypes)

    for name, entries in saved_models.items():
        n_folds = len(entries)
        is_cb = name in ("cb_rank", "cb_yeti")
        if is_cb and cat_active:
            set_int_dtypes(X_test, cat_cols)
            cat_active = False
        elif not is_cb and not cat_active:
            apply_categorical_dtypes(X_test, cat_dtypes)
            cat_active = True

        for entry in entries:
            if name == "lgb_rank":
                booster = lgb.Booster(model_file=entry[0])
                test_preds[name] += booster.predict(X_test) / n_folds
            elif name == "xgb_rank":
                m = xgb.XGBRanker(enable_categorical=True)
                m.load_model(entry[0])
                m.set_params(device="cuda" if use_gpu else "cpu")
                test_preds[name] += m.predict(X_test) / n_folds
            elif name == "xgb_egain":
                m1 = xgb.XGBClassifier(enable_categorical=True)
                m1.load_model(entry[0])
                m1.set_params(device="cuda" if use_gpu else "cpu")
                p1 = m1.predict_proba(X_test)[:, 1]
                m3 = xgb.XGBClassifier(enable_categorical=True)
                m3.load_model(entry[1])
                m3.set_params(device="cuda" if use_gpu else "cpu")
                p3 = m3.predict_proba(X_test)[:, 1]
                test_preds[name] += (p1 + 2.0 * p3) / n_folds
            elif name == "lgb_egain":
                b1 = lgb.Booster(model_file=entry[0])
                b3 = lgb.Booster(model_file=entry[1])
                test_preds[name] += (b1.predict(X_test) + 2.0 * b3.predict(X_test)) / n_folds
            elif is_cb:
                m = CatBoostRanker()
                m.load_model(entry[0])
                test_preds[name] += m.predict(X_test) / n_folds

        _clear_cuda_cache(use_gpu)
        gc.collect()

    return test_preds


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
    tr_cols = build_feature_arrays(train_raw, add_text_features=True, include_raw_history=include_raw_history)
    y_all = train_raw["target"].to_numpy(dtype=np.int8)
    days_all = train_raw["day"].to_numpy(dtype=np.int16)
    pctr_all = train_raw["pctr"].to_numpy(dtype=np.float32)
    tr_sids = train_raw["search_id"]
    tr_iids = train_raw["item_id"].to_numpy()
    tr_meta = train_raw[trans_cols].copy()
    del train_raw
    gc.collect()

    test_raw = load_raw_dataframe(str(data_dir / "test.csv.gz"), is_train=False)
    te_cols = build_feature_arrays(test_raw, add_text_features=True, include_raw_history=include_raw_history)
    te_sids = test_raw["search_id"]
    te_iids = test_raw["item_id"]
    te_meta = test_raw[trans_cols].copy()
    del test_raw
    gc.collect()

    tr_trans, te_trans = compute_transductive_arrays(tr_meta, te_meta)
    tr_cols.update(tr_trans)
    te_cols.update(te_trans)
    del tr_meta, te_meta, tr_trans, te_trans
    gc.collect()

    tr_sid_codes = ensure_contiguous_groups(tr_sids)
    te_sid_codes = ensure_contiguous_groups(te_sids)

    if emb_dirs:
        tr_emb, te_emb = load_embedding_arrays(emb_dirs, tr_sid_codes, te_sid_codes)
        tr_cols.update(tr_emb)
        te_cols.update(te_emb)
        del tr_emb, te_emb
        gc.collect()

    if ce_dir is not None:
        tr_ce, te_ce = load_cross_encoder_arrays(
            ce_dir,
            tr_sid_codes,
            te_sid_codes,
            tr_cols["pctr_zscore"],
            te_cols["pctr_zscore"],
        )
        tr_cols.update(tr_ce)
        te_cols.update(te_ce)
        del tr_ce, te_ce
        gc.collect()

    cat_cols = ["category", "location_id"]

    with tempfile.TemporaryDirectory(prefix="avito_ens_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        x_test_path = tmp_dir / "x_test.pkl"

        # Assemble X_test once, align categoricals with X_train, then offload X_test to disk
        X_test = pd.DataFrame(te_cols)
        del te_cols
        gc.collect()

        X_train = pd.DataFrame(tr_cols)
        del tr_cols
        gc.collect()

        cat_dtypes = fit_categorical_dtypes(X_train, cat_cols, X_test=X_test)
        X_test.to_pickle(x_test_path)
        te_shape = X_test.shape
        del X_test
        gc.collect()

        print(f"Feature matrix ready: X_train={X_train.shape}, X_test(offloaded)={te_shape} [{time.time() - t0:.1f}s]", flush=True)

        pos_mask_all = filter_positive_mask(tr_sids, y_all)
        cat_mode_active = True

        folds = [4] if cv_mode == "holdout" else [0, 1, 2, 3, 4]
        oof_preds: Dict[str, np.ndarray] = {m: np.zeros(len(y_all), dtype=np.float64) for m in model_list}
        saved_models: Dict[str, List[Tuple[str, ...]]] = {m: [] for m in model_list}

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
                p = tmp_dir / f"lgb_rank_f{fold_idx}.txt"
                m.booster_.save_model(str(p))
                saved_models["lgb_rank"].append((str(p),))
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
                p = tmp_dir / f"xgb_rank_f{fold_idx}.ubj"
                m.save_model(str(p))
                saved_models["xgb_rank"].append((str(p),))
                print(f"     xgb_rank best_iter={m.best_iteration} [{time.time() - mt:.1f}s]", flush=True)
                del m
                _clear_cuda_cache(use_gpu)
                gc.collect()

            if "xgb_egain" in model_list:
                mt = time.time()
                print("  -> Training xgb_egain (GPU)...", flush=True)
                p1 = tmp_dir / f"xgb_eg1_f{fold_idx}.ubj"
                p3 = tmp_dir / f"xgb_eg3_f{fold_idx}.ubj"
                oof_preds["xgb_egain"][va_m] = train_xgb_egain_fold(
                    X_train.loc[tr_m], y_all[tr_m],
                    X_train.loc[va_m], y_all[va_m],
                    p1, p3, use_gpu=use_gpu, seed=342 + fold_idx,
                )
                saved_models["xgb_egain"].append((str(p1), str(p3)))
                print(f"     xgb_egain done [{time.time() - mt:.1f}s]", flush=True)

            if "lgb_egain" in model_list:
                mt = time.time()
                print("  -> Training lgb_egain...", flush=True)
                p1 = tmp_dir / f"lgb_eg1_f{fold_idx}.txt"
                p3 = tmp_dir / f"lgb_eg3_f{fold_idx}.txt"
                oof_preds["lgb_egain"][va_m] = train_lgb_egain_fold(
                    X_train.loc[tr_m], y_all[tr_m],
                    X_train.loc[va_m], y_all[va_m],
                    cat_cols, p1, p3, seed=342 + fold_idx,
                )
                saved_models["lgb_egain"].append((str(p1), str(p3)))
                print(f"     lgb_egain done [{time.time() - mt:.1f}s]", flush=True)

            if any(m in model_list for m in need_int_models) and cat_mode_active:
                set_int_dtypes(X_train, cat_cols)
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
                p = tmp_dir / f"cb_qsm_f{fold_idx}.cbm"
                m.save_model(str(p))
                saved_models["cb_rank"].append((str(p),))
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
                p = tmp_dir / f"cb_yeti_f{fold_idx}.cbm"
                m.save_model(str(p))
                saved_models["cb_yeti"].append((str(p),))
                print(f"     cb_yeti best_iter={m.get_best_iteration()} [{time.time() - mt:.1f}s]", flush=True)
                del m
                _clear_cuda_cache(use_gpu)
                gc.collect()

        # Free X_train completely before loading X_test for inference
        del X_train
        gc.collect()

        print("\nPredicting saved models on X_test...", flush=True)
        X_test = pd.read_pickle(x_test_path)
        test_preds = _predict_saved_models_on_test(saved_models, X_test, cat_cols, cat_dtypes, use_gpu)
        del X_test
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
