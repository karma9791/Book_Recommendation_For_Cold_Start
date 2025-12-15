from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

@dataclass
class HybridConfig:
    alpha: float = 0.5
    beta: float = 0.35
    gamma: float = 0.15

def minmax_norm(x: np.ndarray) -> np.ndarray:
    mn, mx = np.nanmin(x), np.nanmax(x)
    if np.isclose(mx - mn, 0.0):
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)

class HybridRecommender:
    def __init__(self, config: HybridConfig):
        self.config = config

    def fuse(self, cf_scores: np.ndarray, cbf_scores: np.ndarray, demo_scores: np.ndarray) -> np.ndarray:
        return (self.config.alpha * minmax_norm(cf_scores) +
                self.config.beta * minmax_norm(cbf_scores) +
                self.config.gamma * minmax_norm(demo_scores))

    def rank_items(self, fused_scores: np.ndarray, item_ids: List[str], top_n: int = 10, exclude: Optional[set[int]] = None) -> List[str]:
        s = fused_scores.copy()
        if exclude:
            s[list(exclude)] = -np.inf
        idx = np.argsort(s)[::-1][:top_n]
        return [item_ids[i] for i in idx if np.isfinite(s[i])]
