"""Train a 5-fold LODO listwise Cross-Encoder on Top-K v1 candidates using Tesla T4 GPU."""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from src.metrics import compute_ndcg_at_10_grouped_numpy
from src.ranking_utils import ensure_contiguous_groups, get_group_sizes, within_search_zscore


def _clean_text(s: str) -> str:
    if not s:
        return ""
    return s.replace("[скрыто]", " ").strip()


def compute_v1_blend_scores(
    v1_dir: Path,
    tr_sid_codes: np.ndarray,
    te_sid_codes: np.ndarray,
    tr_sids: pd.Series,
    tr_iids: np.ndarray,
    y_all: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct v1 OOF and test ensemble scores from saved oof_preds.npz and test_preds.npz."""
    with np.load(v1_dir / "oof_preds.npz") as oof_npz, np.load(v1_dir / "test_preds.npz") as te_npz:
        names = [n for n in oof_npz.files if n in te_npz.files]
        if not names:
            raise ValueError(f"No overlapping model keys in {v1_dir}/oof_preds.npz and test_preds.npz")

        oof_norm = {n: within_search_zscore(oof_npz[n], tr_sid_codes) for n in names}
        te_norm = {n: within_search_zscore(te_npz[n], te_sid_codes) for n in names}

    # Quick simplex optimization on positive OOF searches
    has_pos = np.bincount(tr_sid_codes, weights=(y_all > 0).astype(np.int32)) > 0
    pos_mask = has_pos[tr_sid_codes]
    pos_grp = get_group_sizes(tr_sids.loc[pos_mask])
    pos_items = tr_iids[pos_mask]
    pos_y = y_all[pos_mask]

    mats = np.vstack([oof_norm[n][pos_mask] for n in names])
    rng = np.random.default_rng(42)
    candidates = [np.ones(len(names), dtype=np.float64) / len(names)]
    candidates.extend([np.eye(len(names))[i] for i in range(len(names))])
    candidates.extend(rng.dirichlet(np.ones(len(names)), size=250))

    best_w = candidates[0]
    best_sc = -1.0
    for w in candidates:
        sc, _ = compute_ndcg_at_10_grouped_numpy(pos_grp, pos_items, pos_y, w @ mats)
        if sc > best_sc:
            best_sc = sc
            best_w = w

    print("  [v1 Blend] Reconstructed OOF NDCG@10 = {:.6f} ({})".format(
        best_sc, ", ".join(f"{n}={w:.3f}" for n, w in zip(names, best_w))
    ))
    v1_oof = np.zeros(len(tr_sid_codes), dtype=np.float32)
    v1_test = np.zeros(len(te_sid_codes), dtype=np.float32)
    for n, w in zip(names, best_w):
        v1_oof += (w * oof_norm[n]).astype(np.float32)
        v1_test += (w * te_norm[n]).astype(np.float32)
    return v1_oof, v1_test


def select_top_k_indices(
    sid_codes: np.ndarray,
    scores: np.ndarray,
    top_k: int,
    targets: np.ndarray | None = None,
    ensure_positives: bool = False,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Select top_k row indices per contiguous search_id; optionally ensure all target>0 are kept for training."""
    n = len(sid_codes)
    selected_mask = np.zeros(n, dtype=bool)
    groups: List[np.ndarray] = []

    idx = 0
    while idx < n:
        sid = sid_codes[idx]
        end = idx + 1
        while end < n and sid_codes[end] == sid:
            end += 1

        sz = end - idx
        if sz <= top_k:
            chosen = np.arange(idx, end, dtype=np.int64)
        else:
            sc_blk = scores[idx:end]
            order = np.argsort(-sc_blk, kind="mergesort")
            chosen_local = order[:top_k]

            if ensure_positives and targets is not None:
                t_blk = targets[idx:end]
                pos_local = np.flatnonzero(t_blk > 0)
                if pos_local.size > 0:
                    chosen_set = set(chosen_local.tolist())
                    missing_pos = [p for p in pos_local.tolist() if p not in chosen_set]
                    if missing_pos:
                        # Replace lowest-scoring zero-target items in chosen_local
                        neg_in_chosen = [p for p in chosen_local.tolist()[::-1] if t_blk[p] == 0]
                        replace_cnt = min(len(missing_pos), len(neg_in_chosen))
                        chosen_list = chosen_local.tolist()
                        for m_p, r_p in zip(missing_pos[:replace_cnt], neg_in_chosen[:replace_cnt]):
                            chosen_list[chosen_list.index(r_p)] = m_p
                        chosen_local = np.array(chosen_list, dtype=np.int64)
            chosen = idx + chosen_local

        selected_mask[chosen] = True
        groups.append(chosen)
        idx = end

    return selected_mask, groups


class SearchListDataset(Dataset):
    """Dataset yielding one positive search group (list of candidate row indices) per item."""

    def __init__(self, groups: List[np.ndarray]) -> None:
        self.groups = groups

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, i: int) -> np.ndarray:
        return self.groups[i]


def _make_train_collate(queries: List[str], titles: List[str], targets: np.ndarray, tokenizer, max_length: int):
    def collate_fn(batch_groups: List[np.ndarray]):
        q_list: List[str] = []
        t_list: List[str] = []
        tgt_lists: List[torch.Tensor] = []
        lengths: List[int] = []

        for grp in batch_groups:
            lengths.append(len(grp))
            y = targets[grp].astype(np.float32)
            y_sum = float(y.sum())
            probs = y / y_sum if y_sum > 0 else np.full(len(y), 1.0 / len(y), dtype=np.float32)
            tgt_lists.append(torch.from_numpy(probs))
            for row_i in grp:
                q_list.append(queries[row_i])
                t_list.append(titles[row_i])

        enc = tokenizer(
            q_list,
            t_list,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return enc, tgt_lists, lengths

    return collate_fn


@torch.inference_mode()
def predict_pairs(
    model,
    tokenizer,
    queries: List[str],
    titles: List[str],
    indices: np.ndarray,
    device: str,
    max_length: int = 64,
    batch_size: int = 512,
) -> np.ndarray:
    """Predict scalar logits for selected row indices sorted by combined text length for speed."""
    n = len(indices)
    preds = np.zeros(n, dtype=np.float32)
    if n == 0:
        return preds

    lengths = np.fromiter((len(queries[i]) + len(titles[i]) for i in indices), dtype=np.int32, count=n)
    order = np.argsort(lengths, kind="mergesort")

    model.eval()
    for s in tqdm(range(0, n, batch_size), desc="CE Inference", leave=False):
        b_ord = order[s : s + batch_size]
        b_rows = indices[b_ord]
        q_b = [queries[i] for i in b_rows]
        t_b = [titles[i] for i in b_rows]
        enc = tokenizer(
            q_b,
            t_b,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(device, non_blocking=True)
        token_type_ids = enc.get("token_type_ids")
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            logits = model(**kwargs).logits.squeeze(-1)

        preds[b_ord] = logits.float().cpu().numpy()

    return preds


def run_cross_encoder(
    data_dir: Path,
    v1_out_dir: Path,
    out_dir: Path,
    model_name: str = "cointegrated/rubert-tiny2",
    top_k: int = 20,
    cv_mode: str = "lodo5",
    epochs: int = 2,
    lr: float = 4e-5,
    batch_searches: int = 16,
    max_length: int = 64,
    seed: int = 42,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f"Cross-Encoder T4 pipeline: model={model_name}, top_k={top_k}, cv={cv_mode}, device={device}")

    usecols_tr = ["search_id", "item_id", "day", "query", "title", "target"]
    usecols_te = ["search_id", "query", "title"]
    dtypes = {"search_id": "string", "item_id": "string", "day": "int16", "query": "string", "title": "string"}

    tr = pd.read_csv(data_dir / "train.csv.gz", usecols=usecols_tr, dtype={**dtypes, "target": "int8"}, na_values=[""], keep_default_na=True)
    te = pd.read_csv(data_dir / "test.csv.gz", usecols=usecols_te, dtype={k: v for k, v in dtypes.items() if k in usecols_te}, na_values=[""], keep_default_na=True)

    tr_sids = tr["search_id"]
    tr_iids = tr["item_id"].to_numpy()
    tr_days = tr["day"].to_numpy(dtype=np.int16)
    tr_y = tr["target"].to_numpy(dtype=np.int8)
    tr_q = [_clean_text(x) for x in tr["query"].fillna("").tolist()]
    tr_t = [_clean_text(x) for x in tr["title"].fillna("").tolist()]

    te_sids = te["search_id"]
    te_q = [_clean_text(x) for x in te["query"].fillna("").tolist()]
    te_t = [_clean_text(x) for x in te["title"].fillna("").tolist()]

    tr_sid_codes = ensure_contiguous_groups(tr_sids)
    te_sid_codes = ensure_contiguous_groups(te_sids)
    del tr, te
    gc.collect()

    v1_oof, v1_test = compute_v1_blend_scores(v1_out_dir, tr_sid_codes, te_sid_codes, tr_sids, tr_iids, tr_y)

    # Top-K evaluation indices (strictly v1-selected, zero target leakage)
    tr_eval_top_mask, _ = select_top_k_indices(tr_sid_codes, v1_oof, top_k=top_k, ensure_positives=False)
    te_eval_top_mask, _ = select_top_k_indices(te_sid_codes, v1_test, top_k=top_k, ensure_positives=False)
    te_eval_indices = np.flatnonzero(te_eval_top_mask)

    # Training candidate lists (positive searches with all positives guaranteed inside top-K)
    has_pos_search = np.bincount(tr_sid_codes, weights=(tr_y > 0).astype(np.int32)) > 0
    _, all_tr_groups = select_top_k_indices(
        tr_sid_codes, v1_oof, top_k=top_k, targets=tr_y, ensure_positives=True
    )
    pos_groups_by_day: Dict[int, List[np.ndarray]] = {d: [] for d in range(5)}
    for grp in all_tr_groups:
        if len(grp) >= 2 and has_pos_search[tr_sid_codes[grp[0]]]:
            d = int(tr_days[grp[0]])
            pos_groups_by_day[d].append(grp)

    print(f"Selected Top-{top_k}: train_eval_pairs={int(tr_eval_top_mask.sum()):,}, test_eval_pairs={len(te_eval_indices):,}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    folds = [4] if cv_mode == "holdout" else [0, 1, 2, 3, 4]

    oof_ce = np.full(len(tr_y), np.nan, dtype=np.float32)
    test_ce_sum = np.zeros(len(te_eval_indices), dtype=np.float64)

    for fold_idx, val_day in enumerate(folds):
        f_t0 = time.time()
        train_groups: List[np.ndarray] = []
        for d in range(5):
            if d != val_day:
                train_groups.extend(pos_groups_by_day[d])

        ds = SearchListDataset(train_groups)
        collate_fn = _make_train_collate(tr_q, tr_t, tr_y, tokenizer, max_length=max_length)
        loader = DataLoader(ds, batch_size=batch_searches, shuffle=True, collate_fn=collate_fn, num_workers=0, pin_memory=True)

        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(len(loader) * epochs, 1)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

        for ep in range(epochs):
            model.train()
            ep_loss = 0.0
            n_steps = 0
            for enc, tgt_lists, lengths in tqdm(loader, desc=f"Fold {val_day} Ep {ep+1}/{epochs}", leave=False):
                optimizer.zero_grad(set_to_none=True)
                input_ids = enc["input_ids"].to(device, non_blocking=True)
                attention_mask = enc["attention_mask"].to(device, non_blocking=True)
                kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
                if "token_type_ids" in enc:
                    kwargs["token_type_ids"] = enc["token_type_ids"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                    logits = model(**kwargs).logits.squeeze(-1)
                    logit_chunks = torch.split(logits.float(), lengths)
                    loss = logits.new_zeros((), dtype=torch.float32)
                    for l_chunk, t_probs in zip(logit_chunks, tgt_lists):
                        t_dev = t_probs.to(device, non_blocking=True)
                        loss = loss - torch.sum(t_dev * F.log_softmax(l_chunk, dim=0))
                    loss = loss / float(len(lengths))

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                ep_loss += float(loss.item())
                n_steps += 1

            print(f"  [Fold val_day={val_day}] Epoch {ep+1}/{epochs} listwise_loss={ep_loss / max(n_steps, 1):.4f}")

        val_indices = np.flatnonzero((tr_days == val_day) & tr_eval_top_mask)
        val_ce = predict_pairs(model, tokenizer, tr_q, tr_t, val_indices, device, max_length=max_length)
        oof_ce[val_indices] = val_ce

        # Quick diagnostic: blend CE with v1 inside val_day Top-20
        va_m = tr_days == val_day
        va_grp = get_group_sizes(tr_sid_codes[va_m])
        va_v1_sc, _ = compute_ndcg_at_10_grouped_numpy(va_grp, tr_iids[va_m], tr_y[va_m], v1_oof[va_m])
        ce_z = within_search_zscore(oof_ce[va_m], ensure_contiguous_groups(tr_sid_codes[va_m]))
        va_blend_sc, _ = compute_ndcg_at_10_grouped_numpy(
            va_grp, tr_iids[va_m], tr_y[va_m],
            np.where(tr_eval_top_mask[va_m], v1_oof[va_m] + 0.35 * ce_z, v1_oof[va_m] - 10.0)
        )
        print(f"  [Fold val_day={val_day}] v1={va_v1_sc:.6f} -> v1+0.35*ce={va_blend_sc:.6f} ({va_blend_sc - va_v1_sc:+.6f}) [{time.time()-f_t0:.1f}s]")

        test_ce_fold = predict_pairs(model, tokenizer, te_q, te_t, te_eval_indices, device, max_length=max_length)
        test_ce_sum += test_ce_fold / len(folds)

        del model, optimizer, scheduler, scaler, loader
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()

    test_ce = np.full(len(te_sid_codes), np.nan, dtype=np.float32)
    test_ce[te_eval_indices] = test_ce_sum.astype(np.float32)

    np.savez_compressed(
        out_dir / "train_ce.npz",
        ce_score=oof_ce,
        ce_in_topk=tr_eval_top_mask.astype(np.float32),
    )
    np.savez_compressed(
        out_dir / "test_ce.npz",
        ce_score=test_ce,
        ce_in_topk=te_eval_top_mask.astype(np.float32),
    )
    print(f"Saved train_ce.npz & test_ce.npz to {out_dir} in {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--v1-out-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="cointegrated/rubert-tiny2")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cv", choices=["holdout", "lodo5"], default="lodo5")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--batch-searches", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=64)
    args = parser.parse_args()
    run_cross_encoder(
        data_dir=args.data_dir,
        v1_out_dir=args.v1_out_dir,
        out_dir=args.out_dir,
        model_name=args.model,
        top_k=args.top_k,
        cv_mode=args.cv,
        epochs=args.epochs,
        lr=args.lr,
        batch_searches=args.batch_searches,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
