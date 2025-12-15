from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Callable
import numpy as np
import pandas as pd
from src.evaluation.metrics import precision_at_k, recall_at_k, ndcg_at_k

@dataclass
class EvalConfig:
    seed: int = 42
    k: int = 10

def leave_one_out_split(ratings: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    test_idx = []
    for _, grp in ratings.groupby("user_id"):
        if len(grp) < 2:
            continue
        pick = rng.choice(grp.index.values, size=1, replace=False)[0]
        test_idx.append(pick)
    test = ratings.loc[test_idx]
    train = ratings.drop(index=test_idx)
    return train, test

def evaluate_topk(recommender_fn: Callable[[int, List[str], int], List[str]],
                  test: pd.DataFrame,
                  all_items: List[str],
                  k: int = 10) -> Dict[str, float]:
    precisions, recalls, ndcgs = [], [], []
    for u, grp in test.groupby("user_id"):
        relevant = set(grp["isbn"].tolist())
        recs = recommender_fn(int(u), all_items, k)
        idx_map = {item:i for i,item in enumerate(all_items)}
        rec_ids = [idx_map[i] for i in recs if i in idx_map]
        rel_ids = set(idx_map[i] for i in relevant if i in idx_map)
        precisions.append(precision_at_k(rec_ids, rel_ids, k))
        recalls.append(recall_at_k(rec_ids, rel_ids, k))
        ndcgs.append(ndcg_at_k(rec_ids, rel_ids, k))
    return {
        f"Precision@{k}": float(np.mean(precisions) if precisions else 0.0),
        f"Recall@{k}": float(np.mean(recalls) if recalls else 0.0),
        f"nDCG@{k}": float(np.mean(ndcgs) if ndcgs else 0.0),
    }
