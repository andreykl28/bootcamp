"""Memory-efficient tabular, within-search BM25, and lexical feature engineering."""

from __future__ import annotations

import math
import re
from collections import Counter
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


def _word_bigrams(tokens: List[str]) -> set[Tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _parse_query(
    query: str,
) -> Tuple[str, set[str], List[str], set[Tuple[str, str]], set[str], set[str], set[str], set[str]]:
    qn = _normalize_text(query)
    q_tokens_list = _TOKEN_RE.findall(qn)
    q_tokens = set(q_tokens_list)
    q_bigrams = _word_bigrams(q_tokens_list)
    q_nums = set(_NUM_RE.findall(qn))
    q_long_nums = {x for x in q_nums if len(x) >= 2}
    q_latin = {t for t in q_tokens if _LATIN_RE.fullmatch(t) and not t.isdigit()}
    q_3grams = _char_trigrams(" ".join(q_tokens_list))
    return qn, q_tokens, q_tokens_list, q_bigrams, q_nums, q_long_nums, q_latin, q_3grams


def compute_text_match_features(
    search_ids: Sequence[str],
    queries: Sequence[str],
    titles: Sequence[str],
) -> Dict[str, np.ndarray]:
    """Compute fast lexical, numeric-token, bigram, char-trigram, and within-search BM25 features.

    Assumes rows for each search_id are contiguous (true for train.csv.gz and test.csv.gz).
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
    f_bigram_recall = np.zeros(n, dtype=np.float32)

    f_num_match_ratio = np.zeros(n, dtype=np.float32)
    f_long_num_ratio = np.zeros(n, dtype=np.float32)
    f_num_mismatch = np.zeros(n, dtype=np.float32)
    f_lat_match_ratio = np.zeros(n, dtype=np.float32)
    f_trigram_jaccard = np.zeros(n, dtype=np.float32)
    f_first_q_in_t = np.zeros(n, dtype=np.float32)
    f_last_q_in_t = np.zeros(n, dtype=np.float32)

    f_bm25 = np.zeros(n, dtype=np.float32)
    f_idf_recall = np.zeros(n, dtype=np.float32)

    q_cache: Dict[str, tuple] = {}

    k1 = 1.2
    b = 0.75
    seen_sids: set[str] = set()

    idx = 0
    while idx < n:
        sid = search_ids[idx]
        if sid in seen_sids:
            raise ValueError("Rows for each search_id must be contiguous.")
        seen_sids.add(sid)
        end = idx + 1
        while end < n and search_ids[end] == sid:
            end += 1

        q_raw = queries[idx]
        cached = q_cache.get(q_raw)
        if cached is None:
            q_is_miss = 1.0 if not q_raw else 0.0
            q_has_hidden = 1.0 if "[скрыто]" in q_raw else 0.0
            qn, q_tokens, q_tokens_list, q_bigrams, q_nums, q_long_nums, q_latin, q_3grams = _parse_query(q_raw)
            q_clean_joined = " ".join(q_tokens_list)
            if len(q_cache) < 100_000:
                q_cache[q_raw] = (
                    qn, q_tokens, q_tokens_list, q_bigrams, q_nums, q_long_nums, q_latin, q_3grams,
                    q_is_miss, q_has_hidden, q_clean_joined
                )
        else:
            (
                qn, q_tokens, q_tokens_list, q_bigrams, q_nums, q_long_nums, q_latin, q_3grams,
                q_is_miss, q_has_hidden, q_clean_joined
            ) = cached

        ql = float(len(q_clean_joined))
        qw = float(len(q_tokens_list))

        block_size = end - idx
        block_title_tokens: List[List[str]] = []
        block_title_sets: List[set[str]] = []
        df_counts: Counter[str] = Counter()
        total_dl = 0

        for j in range(idx, end):
            t_raw = titles[j]
            t_is_miss = 1.0 if not t_raw else 0.0
            t_has_hidden = 1.0 if (t_raw and "[скрыто]" in t_raw) else 0.0

            f_q_missing[j] = q_is_miss
            f_t_missing[j] = t_is_miss
            f_q_hidden[j] = q_has_hidden
            f_t_hidden[j] = t_has_hidden

            tn = _normalize_text(t_raw)
            t_tokens_list = _TOKEN_RE.findall(tn)
            t_tokens = set(t_tokens_list)
            t_clean_joined = " ".join(t_tokens_list)

            block_title_tokens.append(t_tokens_list)
            block_title_sets.append(t_tokens)
            total_dl += len(t_tokens_list)
            if q_tokens and t_tokens:
                for qt in q_tokens & t_tokens:
                    df_counts[qt] += 1

            tl = float(len(t_clean_joined))
            tw = float(len(t_tokens_list))
            f_q_len[j] = ql
            f_t_len[j] = tl
            f_q_words[j] = qw
            f_t_words[j] = tw
            f_len_ratio[j] = tl / (ql + 1.0)

            if q_tokens and t_tokens:
                inter = q_tokens & t_tokens
                n_inter = float(len(inter))
                union_len = float(len(q_tokens) + len(t_tokens) - len(inter))
                f_tok_overlap[j] = n_inter
                f_tok_recall[j] = n_inter / float(len(q_tokens))
                f_tok_prec[j] = n_inter / float(len(t_tokens))
                f_tok_jaccard[j] = n_inter / union_len if union_len > 0 else 0.0

                if q_clean_joined and f" {q_clean_joined} " in f" {t_clean_joined} ":
                    f_exact_sub[j] = 1.0

                if q_tokens_list[0] in t_tokens:
                    f_first_q_in_t[j] = 1.0
                if q_tokens_list[-1] in t_tokens:
                    f_last_q_in_t[j] = 1.0

                if q_bigrams:
                    t_bg = _word_bigrams(t_tokens_list)
                    f_bigram_recall[j] = len(q_bigrams & t_bg) / float(len(q_bigrams)) if t_bg else 0.0
                else:
                    f_bigram_recall[j] = -1.0

                pos = 0
                matched_in_order = 0
                t_len_tok = len(t_tokens_list)
                for qt in q_tokens_list:
                    if pos < t_len_tok and qt in t_tokens:
                        try:
                            found = t_tokens_list.index(qt, pos)
                            matched_in_order += 1
                            pos = found + 1
                        except ValueError:
                            pass
                f_order_match[j] = matched_in_order / float(len(q_tokens_list))

                if q_nums:
                    t_nums = set(_NUM_RE.findall(tn))
                    num_inter = len(q_nums & t_nums)
                    f_num_match_ratio[j] = num_inter / float(len(q_nums))
                    if t_nums and num_inter == 0:
                        f_num_mismatch[j] = 1.0
                    if q_long_nums:
                        f_long_num_ratio[j] = len(q_long_nums & t_nums) / float(len(q_long_nums))
                    else:
                        f_long_num_ratio[j] = -1.0
                else:
                    f_num_match_ratio[j] = -1.0
                    f_long_num_ratio[j] = -1.0

                if q_latin:
                    t_lat = {t for t in t_tokens if _LATIN_RE.fullmatch(t) and not t.isdigit()}
                    f_lat_match_ratio[j] = len(q_latin & t_lat) / float(len(q_latin))
                else:
                    f_lat_match_ratio[j] = -1.0

                t_3grams = _char_trigrams(t_clean_joined)
                if q_3grams and t_3grams:
                    tri_inter = len(q_3grams & t_3grams)
                    tri_union = len(q_3grams) + len(t_3grams) - tri_inter
                    f_trigram_jaccard[j] = tri_inter / float(tri_union) if tri_union > 0 else 0.0
            else:
                f_bigram_recall[j] = 0.0 if q_bigrams else -1.0
                f_num_match_ratio[j] = 0.0 if q_nums else -1.0
                f_long_num_ratio[j] = 0.0 if q_long_nums else -1.0
                f_lat_match_ratio[j] = 0.0 if q_latin else -1.0

        if q_tokens and total_dl > 0:
            avgdl = total_dl / float(block_size)
            idfs: Dict[str, float] = {}
            total_idf = 0.0
            for qt in q_tokens:
                df_q = df_counts.get(qt, 0)
                idf = math.log(1.0 + (block_size - df_q + 0.5) / (df_q + 0.5))
                idfs[qt] = idf
                total_idf += idf

            for local_k in range(block_size):
                t_list = block_title_tokens[local_k]
                t_set = block_title_sets[local_k]
                if not t_set:
                    continue
                inter = q_tokens & t_set
                if not inter:
                    continue
                dl = float(len(t_list))
                norm_factor = k1 * (1.0 - b + b * (dl / avgdl))
                bm25_val = 0.0
                matched_idf = 0.0
                for qt in inter:
                    tf = float(t_list.count(qt))
                    idf = idfs[qt]
                    bm25_val += idf * (tf * (k1 + 1.0)) / (tf + norm_factor)
                    matched_idf += idf
                f_bm25[idx + local_k] = bm25_val
                f_idf_recall[idx + local_k] = matched_idf / (total_idf + 1e-6)

        idx = end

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
        "qt_bigram_recall": f_bigram_recall,
        "qt_num_match_ratio": f_num_match_ratio,
        "qt_long_num_ratio": f_long_num_ratio,
        "qt_num_mismatch": f_num_mismatch,
        "qt_lat_match_ratio": f_lat_match_ratio,
        "qt_trigram_jaccard": f_trigram_jaccard,
        "qt_first_tok_in_t": f_first_q_in_t,
        "qt_last_tok_in_t": f_last_q_in_t,
        "qt_bm25": f_bm25,
        "qt_idf_recall": f_idf_recall,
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


def _weighted_pos_price_diff(
    log_price: np.ndarray,
    is_zero: np.ndarray,
    weights: np.ndarray,
    sid_codes: np.ndarray,
) -> np.ndarray:
    """Compute log_price - weighted mean of positive prices in each search (NaN if no positive prices/weights)."""
    valid = (~is_zero) & np.isfinite(log_price) & np.isfinite(weights) & (weights > 0)
    w = np.where(valid, weights.astype(np.float64), 0.0)
    wp = w * np.where(valid, log_price.astype(np.float64), 0.0)
    w_sum = np.bincount(sid_codes, weights=w)[sid_codes]
    wp_sum = np.bincount(sid_codes, weights=wp)[sid_codes]
    has_w = (~is_zero) & (w_sum > 1e-8)
    w_mean = np.where(has_w, wp_sum / np.where(has_w, w_sum, 1.0), np.nan)
    return np.where(has_w, log_price - w_mean, np.nan).astype(np.float32)


def build_feature_arrays(
    df: pd.DataFrame,
    add_text_features: bool = True,
    include_raw_history: bool = True,
) -> Dict[str, np.ndarray]:
    """Build tabular, within-search relative, and lexical feature arrays as a flat dict."""
    from src.ranking_utils import ensure_contiguous_groups

    sid_codes = ensure_contiguous_groups(df["search_id"])
    cols: Dict[str, np.ndarray] = {}

    pctr = df["pctr"].to_numpy(dtype=np.float32)
    pctr_clip = np.clip(pctr, 1e-6, 1.0 - 1e-6)
    price = df["price"].to_numpy(dtype=np.float32)
    age = df["item_age_days"].to_numpy(dtype=np.float32)
    is_zero_price = price <= 0
    log_price = np.log1p(np.clip(price, 0.0, None)).astype(np.float32)
    log_age = np.log1p(np.clip(age, 0.0, None)).astype(np.float32)

    cols["pctr"] = pctr
    cols["pctr_logit"] = np.log(pctr_clip / (1.0 - pctr_clip)).astype(np.float32)
    cols["price_is_zero"] = is_zero_price.astype(np.float32)
    cols["log_price"] = log_price
    cols["log_age"] = log_age
    cols["item_age_days"] = age

    cols["category"] = df["category"].to_numpy(dtype=np.int32)
    cols["location_id"] = df["location_id"].to_numpy(dtype=np.int32)

    uv = df["user_views_7d"].to_numpy(dtype=np.float32)
    uiv = df["user_item_views_7d"].to_numpy(dtype=np.float32)
    ulv = df["user_logcat_views_7d"].to_numpy(dtype=np.float32)
    ulh = df["user_logcat_hours_since_view"].to_numpy(dtype=np.float32)
    uih = df["user_item_hours_since_view"].to_numpy(dtype=np.float32)
    uls = df["user_logcat_view_share_7d"].to_numpy(dtype=np.float32)
    pv = df["price_vs_user_logcat_median_7d"].to_numpy(dtype=np.float32)

    cols["user_known"] = df["user_known"].to_numpy(dtype=np.float32)
    cols["user_history_present"] = df["user_history_present"].to_numpy(dtype=np.float32)
    cols["user_item_views_7d"] = uiv
    cols["user_item_seen"] = (np.nan_to_num(uiv, nan=0.0) > 0).astype(np.float32)
    cols["log_user_logcat_views_7d"] = np.log1p(np.clip(ulv, 0.0, None))
    cols["user_logcat_view_share_7d"] = uls
    cols["log_user_logcat_median_price"] = np.log1p(
        np.clip(df["user_logcat_median_view_price_7d"].to_numpy(dtype=np.float32), 0.0, None)
    )
    cols["price_vs_user_logcat_median_7d"] = pv
    cols["abs_price_vs_user_logcat_median_7d"] = np.abs(pv).astype(np.float32)

    if include_raw_history:
        cols["log_user_views_7d"] = np.log1p(np.clip(uv, 0.0, None))
        cols["user_item_hours_since_view"] = uih
        cols["user_logcat_hours_since_view"] = ulh
        cols["item_age_hours_minus_view"] = (age * np.float32(24.0) - uih).astype(np.float32)

    uiv_0 = np.nan_to_num(uiv, nan=0.0)
    ulv_0 = np.nan_to_num(ulv, nan=0.0)
    uv_0 = np.nan_to_num(uv, nan=0.0)
    cols["uiv_share_of_user"] = (uiv_0 / (uv_0 + 1.0)).astype(np.float32)
    cols["uiv_share_of_logcat"] = (uiv_0 / (ulv_0 + 1.0)).astype(np.float32)
    cols["has_logcat_views"] = (ulv_0 > 0).astype(np.float32)
    cols["pctr_x_uiv"] = (pctr * np.log1p(uiv_0)).astype(np.float32)
    cols["pctr_x_logcat_share"] = (pctr * np.nan_to_num(uls, nan=0.0)).astype(np.float32)

    counts = np.bincount(sid_codes)
    cols["search_size"] = counts[sid_codes].astype(np.float32)

    sid_key = pd.Series(sid_codes, index=df.index)
    rel_cols: Dict[str, np.ndarray] = {}
    for col in [
        "pctr",
        "pctr_logit",
        "log_price",
        "log_age",
        "user_logcat_view_share_7d",
        "abs_price_vs_user_logcat_median_7d",
    ]:
        vals = cols[col]
        s_col = pd.Series(vals, index=df.index)
        g_col = s_col.groupby(sid_key, sort=False)
        mean = g_col.transform("mean").to_numpy(dtype=np.float32)
        std = g_col.transform("std").fillna(0.0).to_numpy(dtype=np.float32)
        c_max = g_col.transform("max").to_numpy(dtype=np.float32)
        c_min = g_col.transform("min").to_numpy(dtype=np.float32)
        is_na = np.isnan(vals)

        rel_cols[f"{col}_diff_mean"] = (vals - mean).astype(np.float32)
        rel_cols[f"{col}_diff_max"] = (vals - c_max).astype(np.float32)
        z = np.where(std > 1e-6, (vals - mean) / np.where(std > 1e-6, std, 1.0), 0.0)
        rel_cols[f"{col}_zscore"] = np.where(is_na, np.nan, z).astype(np.float32)
        rel_cols[f"{col}_pct_rank"] = g_col.rank(pct=True, method="average", na_option="keep").to_numpy(dtype=np.float32)
        if col in ("pctr", "log_price"):
            span = c_max - c_min
            mm = np.where(span > 1e-6, (vals - c_min) / np.where(span > 1e-6, span, 1.0), 0.5)
            rel_cols[f"{col}_minmax"] = np.where(is_na, np.nan, mm).astype(np.float32)
        if col == "pctr":
            rel_cols["pctr_ratio_top1"] = (vals / (c_max + np.float32(1e-4))).astype(np.float32)

    ulh_min = pd.Series(ulh, index=df.index).groupby(sid_key, sort=False).transform("min").to_numpy(dtype=np.float32)
    rel_cols["ulh_diff_search_min"] = (ulh - ulh_min).astype(np.float32)

    ulv_max = pd.Series(ulv_0, index=df.index).groupby(sid_key, sort=False).transform("max").to_numpy(dtype=np.float32)
    rel_cols["user_logcat_is_top"] = ((ulv_0 > 0) & (ulv_0 >= ulv_max - 1e-6)).astype(np.float32)

    rel_cols["price_vs_user_logcat_median_7d_pct_rank"] = (
        pd.Series(pv, index=df.index)
        .groupby(sid_key, sort=False)
        .rank(pct=True, method="average", na_option="keep")
        .to_numpy(dtype=np.float32)
    )

    pos_price = pd.Series(np.where(is_zero_price, np.nan, log_price), index=df.index)
    pos_med = pos_price.groupby(sid_key, sort=False).transform("median").to_numpy(dtype=np.float32)
    rel_cols["log_price_diff_pos_median"] = (log_price - pos_med).astype(np.float32)
    rel_cols["log_price_diff_pctr_weighted"] = _weighted_pos_price_diff(log_price, is_zero_price, pctr, sid_codes)

    rel_cols["pctr_rank_desc"] = (
        pd.Series(pctr, index=df.index)
        .groupby(sid_key, sort=False)
        .rank(ascending=False, method="min")
        .to_numpy(dtype=np.float32)
    )
    rel_cols["rank_diff_pctr_price"] = (rel_cols["pctr_pct_rank"] - rel_cols["log_price_pct_rank"]).astype(np.float32)
    cols.update(rel_cols)

    if add_text_features:
        txt_dict = compute_text_match_features(
            df["search_id"].tolist(),
            df["query"].tolist(),
            df["title"].tolist(),
        )
        cols.update(txt_dict)
        for col in ["qt_tok_jaccard", "qt_tok_recall", "qt_trigram_jaccard", "qt_bm25", "qt_idf_recall"]:
            g_col = pd.Series(txt_dict[col], index=df.index).groupby(sid_key, sort=False)
            mean = g_col.transform("mean").to_numpy(dtype=np.float32)
            cols[f"{col}_diff_mean"] = (txt_dict[col] - mean).astype(np.float32)
            cols[f"{col}_pct_rank"] = g_col.rank(pct=True, method="average").to_numpy(dtype=np.float32)
        cols["log_price_diff_bm25_weighted"] = _weighted_pos_price_diff(
            log_price, is_zero_price, txt_dict["qt_bm25"], sid_codes
        )

    return cols


def build_features(
    df: pd.DataFrame,
    add_text_features: bool = True,
    include_raw_history: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build tabular, within-search relative, and lexical matching features as a DataFrame."""
    cols = build_feature_arrays(
        df,
        add_text_features=add_text_features,
        include_raw_history=include_raw_history,
    )
    out = pd.DataFrame(cols, index=df.index)
    return out, list(out.columns)
