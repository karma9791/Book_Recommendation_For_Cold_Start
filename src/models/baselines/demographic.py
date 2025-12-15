from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder

@dataclass
class DemographicConfig:
    k_clusters: int = 8
    random_state: int = 42

class DemographicRecommender:
    def __init__(self, config: DemographicConfig):
        self.config = config
        self.enc = None
        self.kmeans = None
        self.user_to_cluster: Dict[int,int] = {}
        self.cluster_top_items: Dict[int, List[str]] = {}

    def fit(self, users: pd.DataFrame, ratings: pd.DataFrame, top_n: int = 200) -> None:
        X_cols = [c for c in ["AgeGroup","Country","gender"] if c in users.columns]
        self.enc = OneHotEncoder(handle_unknown="ignore")
        X = self.enc.fit_transform(users[X_cols])
        self.kmeans = KMeans(n_clusters=self.config.k_clusters,
                             random_state=self.config.random_state,
                             n_init="auto")
        clusters = self.kmeans.fit_predict(X)

        users2 = users.copy()
        users2["cluster"] = clusters
        self.user_to_cluster = dict(zip(users2["user_id"].tolist(), users2["cluster"].tolist()))

        merged = ratings.merge(users2[["user_id","cluster"]], on="user_id", how="inner")
        g = merged.groupby(["cluster","isbn"]).agg(avg=("rating","mean"), cnt=("rating","size")).reset_index()
        g["score"] = g["avg"] * np.log1p(g["cnt"])
        for c in sorted(g["cluster"].unique()):
            sub = g[g["cluster"] == c].sort_values("score", ascending=False).head(top_n)
            self.cluster_top_items[int(c)] = sub["isbn"].tolist()

    def recommend(self, user_id: int, top_n: int = 10) -> List[str]:
        c = self.user_to_cluster.get(user_id, None)
        return self.cluster_top_items.get(int(c), [])[:top_n] if c is not None else []

    def predict_score(self, user_id: int, isbn: str) -> float:
        recs = self.recommend(user_id, top_n=100)
        return 1.0 / (recs.index(isbn)+1) if isbn in recs else 0.0
