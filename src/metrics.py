"""Exact competition evaluation metric: mean NDCG@10 over positive searches."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple


def compute_ndcg_at_10(
    search_ids: Sequence[str],
    item_ids: Sequence[str],
    targets: Sequence[float],
    scores: Sequence[float],
    cutoff: int = 10,
) -> Tuple[float, int]:
    """Compute mean NDCG@cutoff over searches with at least one target > 0.

    Matches the Stepik / README specification:
    - Sort within each search_id by score descending, then item_id ascending (lexicographic).
    - Gain at 1-based rank i is target / log2(i + 1).
    - Divide DCG@cutoff by IDCG@cutoff (optimal descending target order).
    - Average equally across all searches where max(target) > 0.

    Returns:
        (mean_ndcg, num_positive_searches)
    """
    n = len(search_ids)
    if not (len(item_ids) == len(targets) == len(scores) == n):
        raise ValueError("All input sequences must have the same length.")

    discounts = [1.0 / math.log2(i + 2) for i in range(cutoff)]

    grouped: Dict[str, List[Tuple[float, str, float]]] = {}
    for sid, iid, tgt, sc in zip(search_ids, item_ids, targets, scores):
        if not math.isfinite(sc):
            raise ValueError(f"Non-finite score encountered: {sc}")
        grouped.setdefault(sid, []).append((float(sc), str(iid), float(tgt)))

    total_ndcg = 0.0
    pos_searches = 0

    for rows in grouped.values():
        pos_targets = sorted((r[2] for r in rows if r[2] > 0), reverse=True)
        if not pos_targets:
            continue

        idcg = sum(t * discounts[i] for i, t in enumerate(pos_targets[:cutoff]))
        if idcg <= 0.0:
            continue

        rows.sort(key=lambda r: (-r[0], r[1]))
        dcg = sum(r[2] * discounts[i] for i, r in enumerate(rows[:cutoff]))
        total_ndcg += dcg / idcg
        pos_searches += 1

    if pos_searches == 0:
        return 0.0, 0
    return total_ndcg / pos_searches, pos_searches


def compute_ndcg_at_10_grouped_numpy(
    group_sizes,
    item_ids,
    targets,
    scores,
    cutoff: int = 10,
) -> Tuple[float, int]:
    """Fast vectorized/sliced NDCG@cutoff when rows are already contiguous by search_id.

    Requires numpy. Designed for fast validation inside Colab / training loops.
    """
    import numpy as np

    discounts = 1.0 / np.log2(np.arange(2, cutoff + 2, dtype=np.float64))
    scores_arr = np.asarray(scores, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.float64)
    items_arr = np.asarray(item_ids)

    if not np.isfinite(scores_arr).all():
        raise ValueError("Scores contain NaN or Inf.")

    total_ndcg = 0.0
    pos_searches = 0
    offset = 0

    for sz in group_sizes:
        end = offset + int(sz)
        t_slice = targets_arr[offset:end]
        if np.any(t_slice > 0):
            s_slice = scores_arr[offset:end]
            i_slice = items_arr[offset:end]
            k = min(cutoff, end - offset)

            # Ideal DCG
            ideal_t = np.sort(t_slice)[::-1][:k]
            idcg = float(np.dot(ideal_t, discounts[:k]))

            if idcg > 0.0:
                # Sort by (-score, item_id) -> lexsort sorts by last key first
                order = np.lexsort((i_slice, -s_slice))[:k]
                dcg = float(np.dot(t_slice[order], discounts[:k]))
                total_ndcg += dcg / idcg
                pos_searches += 1
        offset = end

    if pos_searches == 0:
        return 0.0, 0
    return total_ndcg / pos_searches, pos_searches
