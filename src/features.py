"""Memory-efficient tabular and lexical feature engineering for search ranking."""

from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

NUMERIC_RAW_COLS = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

CAT_RAW_COLS = ["category", "location_id"]

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")
_NUM_RE = re.compile(r"\d+")
_LATIN_RE = re.compile(r"[a-z0-9]+")


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    return text.lower().replace("ё", "е").replace("[скрыто]", " ")


def _char_trigrams(text: str) -> set[str]:
    s = f" {text} "
    if len(s) < 3:
        return {s} if s.strip() else set()
    return {s[i : i + 3] for i in range(len(s) - 2)}


def _parse_query(query: str) -> Tuple[str, set[str], List[str], set[str], set[str], set[str]]:
    qn = _normalize_text(query)
    q_tokens_list = _TOKEN_RE.findall(qn)
    q_tokens = set(q_tokens_list)
    q_nums = set(_NUM_RE.findall(qn))
    q_latin = {t for t in q_tokens if _LATIN_RE.fullmatch(t) and not t.isdigit()}
    q_3grams = _char_trigrams(" ".join(q_tokens_list))
    return qn, q_tokens, q_tokens_list, q_nums, q_latin, q_3grams


def compute_text_match_features(
    search_ids: Sequence[str],
    queries: Sequence[str],
    titles: Sequence[str],
) -> Dict[str, np.ndarray]:
    """Compute fast lexical, numeric-token, and character-trigram query-title features.

    Caches query parsing across consecutive rows of the same search_id.
    """
    n = len(search_ids)
    f_q_missing = np.zeros(n, dtype=np.float32)
    f_t_missing = np.zeros(n, dtype=np.float32)
    f_q_hidden = np.zeros(n, dtype=np.float32)
    f_t_hidden = np.zeros(n, dtype=np.float32)

    f_q_len = np.zeros(n, dtype=np.float32)
    f_t_len = np.zeros(n, dtype=np.float32)
    f_q_words = np.zeros(n, dtype=np.float32)
    f_t_words = np.zeros(n, dtype=np.float32)
    f_len_ratio = np.zeros(n, dtype=np.float32)

    f_exact_sub = np.zeros(n, dtype=np.float32)
    f_tok_overlap = np.zeros(n, dtype=np.float32)
    f_tok_recall = np.zeros(n, dtype=np.float32)
    f_tok_prec = np.zeros(n, dtype=np.float32)
    f_tok_jaccard = np.zeros(n, dtype=np.float32)
    f_order_match = np.zeros(n, dtype=np.float32)

    f_num_match_ratio = np.zeros(n, dtype=np.float32)
    f_num_mismatch = np.zeros(n, dtype=np.float32)
    f_lat_match_ratio = np.zeros(n, dtype=np.float32)
    f_trigram_jaccard = np.zeros(n, dtype=np.float32)
    f_first_q_in_t = np.zeros(n, dtype=np.float32)

    prev_sid = None
    q_raw_prev = ""
    qn = ""
    q_tokens: set[str] = set()
    q_tokens_list: List[str] = []
    q_nums: set[str] = set()
    q_latin: set[str] = set()
    q_3grams: set[str] = set()
    q_has_hidden = 0.0
    q_is_miss = 0.0
    q_clean_joined = ""

    # Small LRU-style dict for repeated queries even if non-contiguous
    q_cache: Dict[str, Tuple[str, set[str], List[str], set[str], set[str], set[str], float, float, str]] = {}

    for idx in range(n):
        sid = search_ids[idx]
        if sid != prev_sid:
            prev_sid = sid
            q_raw = queries[idx]
            if q_raw != q_raw_prev or idx == 0:
                q_raw_prev = q_raw
                cached = q_cache.get(q_raw)
                if cached is None:
                    q_is_miss = 1.0 if not q_raw else 0.0
                    q_has_hidden = 1.0 if "[скрыто]" in q_raw else 0.0
                    qn, q_tokens, q_tokens_list, q_nums, q_latin, q_3grams = _parse_query(q_raw)
                    q_clean_joined = " ".join(q_tokens_list)
                    if len(q_cache) < 100_000:
                        q_cache[q_raw] = (
                            qn, q_tokens, q_tokens_list, q_nums, q_latin, q_3grams,
                            q_is_miss, q_has_hidden, q_clean_joined
                        )
                else:
                    qn, q_tokens, q_tokens_list, q_nums, q_latin, q_3grams, q_is_miss, q_has_hidden, q_clean_joined = cached

        t_raw = titles[idx]
        t_is_miss = 1.0 if not t_raw else 0.0
        t_has_hidden = 1.0 if (t_raw and "[скрыто]" in t_raw) else 0.0

        f_q_missing[idx] = q_is_miss
        f_t_missing[idx] = t_is_miss
        f_q_hidden[idx] = q_has_hidden
        f_t_hidden[idx] = t_has_hidden

        tn = _normalize_text(t_raw)
        t_tokens_list = _TOKEN_RE.findall(tn)
        t_tokens = set(t_tokens_list)
        t_clean_joined = " ".join(t_tokens_list)

        ql = float(len(q_clean_joined))
        tl = float(len(t_clean_joined))
        qw = float(len(q_tokens_list))
        tw = float(len(t_tokens_list))

        f_q_len[idx] = ql
        f_t_len[idx] = tl
        f_q_words[idx] = qw
        f_t_words[idx] = tw
        f_len_ratio[idx] = tl / (ql + 1.0)

        if q_tokens and t_tokens:
            inter = q_tokens & t_tokens
            n_inter = float(len(inter))
            union_len = float(len(q_tokens) + len(t_tokens) - len(inter))
            f_tok_overlap[idx] = n_inter
            f_tok_recall[idx] = n_inter / float(len(q_tokens))
            f_tok_prec[idx] = n_inter / float(len(t_tokens))
            f_tok_jaccard[idx] = n_inter / union_len if union_len > 0 else 0.0

            if q_clean_joined and q_clean_joined in t_clean_joined:
                f_exact_sub[idx] = 1.0

            if q_tokens_list[0] in t_tokens:
                f_first_q_in_t[idx] = 1.0

            # Prefix/in-order token match fraction
            pos = 0
            matched_in_order = 0
            for qt in q_tokens_list:
                try:
                    found = t_tokens_list.index(qt, pos)
                    matched_in_order += 1
                    pos = found + 1
                except ValueError:
                    pass
            f_order_match[idx] = matched_in_order / float(len(q_tokens_list))

            if q_nums:
                t_nums = set(_NUM_RE.findall(tn))
                num_inter = len(q_nums & t_nums)
                f_num_match_ratio[idx] = num_inter / float(len(q_nums))
                if t_nums and num_inter == 0:
                    f_num_mismatch[idx] = 1.0
            else:
                f_num_match_ratio[idx] = -1.0

            if q_latin:
                t_lat = {t for t in t_tokens if _LATIN_RE.fullmatch(t) and not t.isdigit()}
                f_lat_match_ratio[idx] = len(q_latin & t_lat) / float(len(q_latin))
            else:
                f_lat_match_ratio[idx] = -1.0

            t_3grams = _char_trigrams(t_clean_joined)
            if q_3grams and t_3grams:
                tri_inter = len(q_3grams & t_3grams)
                tri_union = len(q_3grams) + len(t_3grams) - tri_inter
                f_trigram_jaccard[idx] = tri_inter / float(tri_union) if tri_union > 0 else 0.0
        else:
            f_num_match_ratio[idx] = -1.0
            f_lat_match_ratio[idx] = -1.0

    return {
        "q_missing": f_q_missing,
        "t_missing": f_t_missing,
        "q_hidden": f_q_hidden,
        "t_hidden": f_t_hidden,
        "q_len": f_q_len,
        "t_len": f_t_len,
        "q_words": f_q_words,
        "t_words": f_t_words,
        "t_q_len_ratio": f_len_ratio,
        "qt_exact_sub": f_exact_sub,
        "qt_tok_overlap": f_tok_overlap,
        "qt_tok_recall": f_tok_recall,
        "qt_tok_prec": f_tok_prec,
        "qt_tok_jaccard": f_tok_jaccard,
        "qt_order_match": f_order_match,
        "qt_num_match_ratio": f_num_match_ratio,
        "qt_num_mismatch": f_num_mismatch,
        "qt_lat_match_ratio": f_lat_match_ratio,
        "qt_trigram_jaccard": f_trigram_jaccard,
        "qt_first_tok_in_t": f_first_q_in_t,
    }


def load_raw_dataframe(csv_gz_path: str, is_train: bool = True) -> pd.DataFrame:
    """Load train or test CSV.GZ in compact float32/int32 dtypes (~1.1 GB for train)."""
    dtype_map = {
        "search_id": "string",
        "item_id": "string",
        "day": "int16",
        "pctr": "float32",
        "price": "float32",
        "item_age_days": "float32",
        "category": "int32",
        "location_id": "int32",
        "query": "string",
        "title": "string",
        "user_known": "float32",
        "user_history_present": "float32",
        "user_views_7d": "float32",
        "user_item_views_7d": "float32",
        "user_logcat_views_7d": "float32",
        "user_item_hours_since_view": "float32",
        "user_logcat_view_share_7d": "float32",
        "user_logcat_hours_since_view": "float32",
        "user_logcat_median_view_price_7d": "float32",
        "price_vs_user_logcat_median_7d": "float32",
    }
    if is_train:
        dtype_map["target"] = "int8"

    df = pd.read_csv(
        csv_gz_path,
        dtype=dtype_map,
        na_values=[""],
        keep_default_na=True,
    )
    df["query"] = df["query"].fillna("")
    df["title"] = df["title"].fillna("")
    return df


def build_features(df: pd.DataFrame, add_text_features: bool = True) -> Tuple[pd.DataFrame, List[str]]:
    """Create tabular, within-search relative, and lexical matching features.

    IMPORTANT: Excludes raw `day`, `search_id`, `item_id`, `target` from feature_cols
    because `day` ranges [0..4] in train and [8..12] in test.
    """
    out = pd.DataFrame(index=df.index)

    # 1. Clean base numeric features
    pctr = df["pctr"].to_numpy(dtype=np.float32)
    pctr_clip = np.clip(pctr, 1e-6, 1.0 - 1e-6)
    price = df["price"].to_numpy(dtype=np.float32)
    age = df["item_age_days"].to_numpy(dtype=np.float32)

    out["pctr"] = pctr
    out["pctr_logit"] = np.log(pctr_clip / (1.0 - pctr_clip)).astype(np.float32)
    out["price_is_zero"] = (price <= 0).astype(np.float32)
    out["log_price"] = np.log1p(np.clip(price, 0.0, None)).astype(np.float32)
    out["log_age"] = np.log1p(np.clip(age, 0.0, None)).astype(np.float32)
    out["item_age_days"] = age

    # Categoricals (kept as int32; convert to category if desired for LightGBM/CatBoost)
    out["category"] = df["category"].to_numpy(dtype=np.int32)
    out["location_id"] = df["location_id"].to_numpy(dtype=np.int32)

    # User & history features
    out["user_known"] = df["user_known"].to_numpy(dtype=np.float32)
    out["user_history_present"] = df["user_history_present"].to_numpy(dtype=np.float32)
    out["log_user_views_7d"] = np.log1p(np.clip(df["user_views_7d"].to_numpy(dtype=np.float32), 0.0, None))
    out["user_item_views_7d"] = df["user_item_views_7d"].to_numpy(dtype=np.float32)
    out["user_item_seen"] = (df["user_item_views_7d"].fillna(0) > 0).astype(np.float32)
    out["log_user_logcat_views_7d"] = np.log1p(np.clip(df["user_logcat_views_7d"].to_numpy(dtype=np.float32), 0.0, None))
    out["user_logcat_view_share_7d"] = df["user_logcat_view_share_7d"].to_numpy(dtype=np.float32)
    out["user_item_hours_since_view"] = df["user_item_hours_since_view"].to_numpy(dtype=np.float32)
    out["user_logcat_hours_since_view"] = df["user_logcat_hours_since_view"].to_numpy(dtype=np.float32)
    out["log_user_logcat_median_price"] = np.log1p(
        np.clip(df["user_logcat_median_view_price_7d"].to_numpy(dtype=np.float32), 0.0, None)
    )
    pv = df["price_vs_user_logcat_median_7d"].to_numpy(dtype=np.float32)
    out["price_vs_user_logcat_median_7d"] = pv
    out["abs_price_vs_user_logcat_median_7d"] = np.abs(pv).astype(np.float32)

    # Interactions
    out["uiv_share_of_user"] = (
        df["user_item_views_7d"].fillna(0).to_numpy(dtype=np.float32)
        / (df["user_views_7d"].fillna(0).to_numpy(dtype=np.float32) + 1.0)
    ).astype(np.float32)
    out["item_age_hours_minus_view"] = (
        age * np.float32(24.0) - df["user_item_hours_since_view"].to_numpy(dtype=np.float32)
    ).astype(np.float32)
    out["pctr_x_uiv"] = (pctr * np.log1p(df["user_item_views_7d"].fillna(0).to_numpy(dtype=np.float32))).astype(np.float32)

    # 2. Within-search context & relative ranking features
    # Note: search_id rows are contiguous, sort=False preserves exact row order!
    # Factorizing search_id to int32 makes Pandas groupby ~3-5x faster than string keys.
    sid_codes = pd.factorize(df["search_id"], sort=False)[0]
    counts = np.bincount(sid_codes)
    out["search_size"] = counts[sid_codes].astype(np.float32)
    sid_key = pd.Series(sid_codes, index=df.index)

    # Relative stats for key item-varying features
    grp = out.groupby(sid_key, sort=False)
    for col in ["pctr", "pctr_logit", "log_price", "log_age", "user_logcat_view_share_7d", "abs_price_vs_user_logcat_median_7d"]:
        g_col = grp[col]
        mean = g_col.transform("mean").to_numpy(dtype=np.float32)
        std = g_col.transform("std").fillna(0.0).to_numpy(dtype=np.float32)
        c_max = g_col.transform("max").to_numpy(dtype=np.float32)
        c_min = g_col.transform("min").to_numpy(dtype=np.float32)
        vals = out[col].to_numpy(dtype=np.float32)

        out[f"{col}_diff_mean"] = (vals - mean).astype(np.float32)
        out[f"{col}_diff_max"] = (vals - c_max).astype(np.float32)
        out[f"{col}_zscore"] = np.where(std > 1e-6, (vals - mean) / (std + 1e-6), 0.0).astype(np.float32)
        out[f"{col}_pct_rank"] = g_col.rank(pct=True, method="average", na_option="keep").to_numpy(dtype=np.float32)
        if col in ("pctr", "log_price"):
            span = c_max - c_min
            out[f"{col}_minmax"] = np.where(span > 1e-6, (vals - c_min) / (span + 1e-6), 0.5).astype(np.float32)

    # Search-level positive price median (excluding price==0 if possible)
    pos_price = out["log_price"].where(out["price_is_zero"] == 0, np.nan)
    pos_med = pos_price.groupby(sid_key, sort=False).transform("median").to_numpy(dtype=np.float32)
    out["log_price_diff_pos_median"] = (out["log_price"].to_numpy(dtype=np.float32) - pos_med).astype(np.float32)

    # Exact rank of pctr descending (1 = highest pctr in search)
    out["pctr_rank_desc"] = grp["pctr"].rank(ascending=False, method="min").to_numpy(dtype=np.float32)
    out["rank_diff_pctr_price"] = (out["pctr_pct_rank"] - out["log_price_pct_rank"]).astype(np.float32)

    # 3. Lexical query-title match features + within-search relative text rank
    if add_text_features:
        txt_dict = compute_text_match_features(
            df["search_id"].tolist(),
            df["query"].tolist(),
            df["title"].tolist(),
        )
        for k, arr in txt_dict.items():
            out[k] = arr

        # Relative text relevance inside the search
        t_grp = out.groupby(sid_key, sort=False)
        for col in ["qt_tok_jaccard", "qt_tok_recall", "qt_trigram_jaccard"]:
            g_col = t_grp[col]
            mean = g_col.transform("mean").to_numpy(dtype=np.float32)
            out[f"{col}_diff_mean"] = (out[col].to_numpy(dtype=np.float32) - mean).astype(np.float32)
            out[f"{col}_pct_rank"] = g_col.rank(pct=True, method="average").to_numpy(dtype=np.float32)

    feature_cols = list(out.columns)
    return out, feature_cols
