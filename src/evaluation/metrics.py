from __future__ import annotations
import numpy as np
from typing import List

def precision_at_k(recommended: List[int], relevant: set[int], k: int) -> float:
    rec_k = recommended[:k]
    return sum(1 for i in rec_k if i in relevant) / float(k) if k else 0.0

def recall_at_k(recommended: List[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    rec_k = recommended[:k]
    return sum(1 for i in rec_k if i in relevant) / float(len(relevant))

def dcg_at_k(recommended: List[int], relevant: set[int], k: int) -> float:
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1.0 / np.log2(rank + 1)
    return float(dcg)

def ndcg_at_k(recommended: List[int], relevant: set[int], k: int) -> float:
    dcg = dcg_at_k(recommended, relevant, k)
    ideal = min(k, len(relevant))
    if ideal == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal + 1))
    return float(dcg / idcg)

def catalog_coverage(all_recs: List[List[int]], n_items: int) -> float:
    recommended_items = set()
    for recs in all_recs:
        recommended_items.update(recs)
    return len(recommended_items) / float(n_items) if n_items else 0.0
