"""Compute Russian semantic query-title and search-context features on Tesla T4 GPU."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from src.ranking_utils import ensure_contiguous_groups


def _clean_for_encoder(text: str) -> str:
    if not text:
        return ""
    return text.replace("[скрыто]", " ").strip()


@torch.inference_mode()
def encode_unique_texts(
    texts: List[str],
    tokenizer,
    model,
    device: str,
    max_length: int = 48,
    batch_size: int = 512,
    prefix: str = "",
) -> np.ndarray:
    """Encode unique strings sorted by length into L2-normalized float16 embeddings."""
    n = len(texts)
    hidden_size = model.config.hidden_size
    out = np.zeros((n, hidden_size), dtype=np.float16)
    if n == 0:
        return out

    # Sort indices by length to minimize padding per batch
    lengths = np.fromiter((len(t) for t in texts), dtype=np.int32, count=n)
    order = np.argsort(lengths, kind="mergesort")

    for start in tqdm(range(0, n, batch_size), desc=f"Encoding ({max_length} tok)", leave=False):
        batch_idx = order[start : start + batch_size]
        batch_texts = [prefix + texts[i] if texts[i] else "" for i in batch_idx]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            token_embs = outputs.last_hidden_state
            mask_exp = attention_mask.unsqueeze(-1).type_as(token_embs)
            pooled = (token_embs * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-6)
            normed = F.normalize(pooled.float(), p=2, dim=-1)

        arr = normed.cpu().numpy().astype(np.float16)
        for k, orig_i in enumerate(batch_idx):
            if not texts[orig_i]:
                arr[k] = 0.0
        out[batch_idx] = arr

    return out


def compute_split_emb_features(
    sid_codes: np.ndarray,
    pctr: np.ndarray,
    q_idx: np.ndarray,
    t_idx: np.ndarray,
    q_emb: np.ndarray,
    t_emb: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute query-title cosine, top-pctr title cosine, and pctr-centroid cosine."""
    n = len(sid_codes)
    if n > 1 and not np.all(sid_codes[1:] >= sid_codes[:-1]):
        raise ValueError("sid_codes must be contiguous.")

    emb_cos_qt = np.zeros(n, dtype=np.float32)
    emb_cos_top = np.zeros(n, dtype=np.float32)
    emb_cos_cent = np.zeros(n, dtype=np.float32)

    chunk = 100_000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        qe = q_emb[q_idx[s:e]].astype(np.float32)
        te = t_emb[t_idx[s:e]].astype(np.float32)
        emb_cos_qt[s:e] = np.einsum("ij,ij->i", qe, te)

    idx = 0
    while idx < n:
        sid = sid_codes[idx]
        end = idx + 1
        while end < n and sid_codes[end] == sid:
            end += 1

        te_blk = t_emb[t_idx[idx:end]].astype(np.float32)
        raw_p = np.nan_to_num(pctr[idx:end].astype(np.float32), nan=0.0)

        if np.any(raw_p > 0.0):
            top_pos = int(np.argmax(raw_p))
            emb_cos_top[idx:end] = te_blk @ te_blk[top_pos]
            p_weights = np.clip(raw_p, 1e-4, None)
        else:
            emb_cos_top[idx:end] = 0.0
            p_weights = np.ones(end - idx, dtype=np.float32)

        cent = (p_weights[:, None] * te_blk).sum(axis=0)
        norm = float(np.linalg.norm(cent))
        if norm > 1e-6:
            cent /= norm
            emb_cos_cent[idx:end] = te_blk @ cent

        idx = end

    return {
        "emb_cos_qt": emb_cos_qt,
        "emb_cos_to_top_pctr": emb_cos_top,
        "emb_cos_to_centroid": emb_cos_cent,
    }


def run_embeddings(
    data_dir: Path,
    out_dir: Path,
    model_name: str = "cointegrated/rubert-tiny2",
    batch_size: int = 512,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device={device}, model={model_name}")

    usecols = ["search_id", "pctr", "query", "title"]
    dtypes = {"search_id": "string", "pctr": "float32", "query": "string", "title": "string"}
    tr = pd.read_csv(data_dir / "train.csv.gz", usecols=usecols, dtype=dtypes, na_values=[""], keep_default_na=True)
    te = pd.read_csv(data_dir / "test.csv.gz", usecols=usecols, dtype=dtypes, na_values=[""], keep_default_na=True)

    n_tr = len(tr)
    tr_sid = ensure_contiguous_groups(tr["search_id"])
    te_sid = ensure_contiguous_groups(te["search_id"])
    tr_pctr = tr["pctr"].to_numpy(dtype=np.float32)
    te_pctr = te["pctr"].to_numpy(dtype=np.float32)

    # Factorize queries and titles sequentially and free raw DataFrames before allocating embeddings
    all_q = [_clean_for_encoder(x) for x in tr["query"].fillna("").tolist()]
    all_q.extend(_clean_for_encoder(x) for x in te["query"].fillna("").tolist())
    tr.drop(columns=["search_id", "pctr", "query"], inplace=True)
    te.drop(columns=["search_id", "pctr", "query"], inplace=True)
    q_codes, uniq_q = pd.factorize(pd.Series(all_q), sort=False)
    uniq_q_list = uniq_q.tolist()
    del all_q, uniq_q

    all_t = [_clean_for_encoder(x) for x in tr["title"].fillna("").tolist()]
    all_t.extend(_clean_for_encoder(x) for x in te["title"].fillna("").tolist())
    del tr, te
    t_codes, uniq_t = pd.factorize(pd.Series(all_t), sort=False)
    uniq_t_list = uniq_t.tolist()
    del all_t, uniq_t
    gc.collect()

    print(f"Unique queries: {len(uniq_q_list):,}, unique titles: {len(uniq_t_list):,} (loaded in {time.time()-t0:.1f}s)")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    is_e5 = "e5" in model_name.lower()
    q_prefix = "query: " if is_e5 else ""
    t_prefix = "passage: " if is_e5 else ""

    q_emb = encode_unique_texts(uniq_q_list, tokenizer, model, device, max_length=32, batch_size=batch_size, prefix=q_prefix)
    t_emb = encode_unique_texts(uniq_t_list, tokenizer, model, device, max_length=48, batch_size=batch_size, prefix=t_prefix)
    print(f"Encoded all unique texts in {time.time()-t0:.1f}s")

    del model, tokenizer, uniq_q_list, uniq_t_list
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    tr_feats = compute_split_emb_features(tr_sid, tr_pctr, q_codes[:n_tr], t_codes[:n_tr], q_emb, t_emb)
    te_feats = compute_split_emb_features(te_sid, te_pctr, q_codes[n_tr:], t_codes[n_tr:], q_emb, t_emb)
    del q_emb, t_emb, q_codes, t_codes
    gc.collect()

    np.savez_compressed(out_dir / "train_emb.npz", **tr_feats)
    np.savez_compressed(out_dir / "test_emb.npz", **te_feats)
    print(f"Saved train_emb.npz & test_emb.npz to {out_dir} in {time.time()-t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="cointegrated/rubert-tiny2")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    run_embeddings(args.data_dir, args.out_dir, model_name=args.model, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
