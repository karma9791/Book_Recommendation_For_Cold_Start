from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse

@dataclass
class CFKNNConfig:
    k: int = 50

class CollaborativeFilteringKNN:
    def __init__(self, config: CFKNNConfig):
        self.config = config
        self.user_index: Dict[int, int] = {}
        self.item_index: Dict[str, int] = {}
        self.index_item: List[str] = []
        self.R = None
        self.item_sim = None

    def fit(self, ratings: pd.DataFrame) -> None:
        users = ratings["user_id"].unique().tolist()
        items = ratings["isbn"].unique().tolist()
        self.user_index = {u:i for i,u in enumerate(users)}
        self.item_index = {it:i for i,it in enumerate(items)}
        self.index_item = items

        rows = ratings["user_id"].map(self.user_index).values
        cols = ratings["isbn"].map(self.item_index).values
        data = ratings["rating"].astype(float).values
        self.R = sparse.csr_matrix((data, (rows, cols)), shape=(len(users), len(items)))
        self.item_sim = cosine_similarity(self.R.T, dense_output=False)

    def recommend(self, user_id: int, top_n: int = 10) -> List[str]:
        if user_id not in self.user_index:
            return []
        uidx = self.user_index[user_id]
        user_ratings = self.R[uidx]
        seen = set(user_ratings.indices.tolist())

        scores = np.zeros(self.R.shape[1], dtype=float)
        for item_idx, rating in zip(user_ratings.indices, user_ratings.data):
            sims = self.item_sim[item_idx].toarray().ravel()
            scores += sims * rating

        scores[list(seen)] = -np.inf
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.index_item[i] for i in top_idx if np.isfinite(scores[i])]

    def predict_score(self, user_id: int, isbn: str) -> float:
        recs = self.recommend(user_id, top_n=100)
        return 1.0 / (recs.index(isbn)+1) if isbn in recs else 0.0
