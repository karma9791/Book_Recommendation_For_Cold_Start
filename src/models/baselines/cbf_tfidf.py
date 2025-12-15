from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

@dataclass
class CBFConfig:
    tfidf_path: str
    books_path: str

class ContentBasedTFIDF:
    def __init__(self, config: CBFConfig):
        self.config = config
        self.books = None
        self.tfidf = None
        self.isbn_to_idx: Dict[str,int] = {}
        self.idx_to_isbn: List[str] = []

    def fit(self) -> None:
        self.books = pd.read_parquet(self.config.books_path)
        self.tfidf = sparse.load_npz(self.config.tfidf_path)
        self.idx_to_isbn = self.books["isbn"].tolist()
        self.isbn_to_idx = {isbn:i for i,isbn in enumerate(self.idx_to_isbn)}

    def build_user_profile(self, user_history: pd.DataFrame):
        idxs = [self.isbn_to_idx[i] for i in user_history["isbn"].tolist() if i in self.isbn_to_idx]
        if not idxs:
            return None, set()
        mat = self.tfidf[idxs]
        w = user_history["rating"].astype(float).values[:len(idxs)]
        w = w / (w.sum() + 1e-9)
        profile = w @ mat
        return profile, set(idxs)

    def recommend(self, user_history: pd.DataFrame, top_n: int = 10) -> List[str]:
        profile, exclude = self.build_user_profile(user_history)
        if profile is None:
            return []
        sims = cosine_similarity(profile, self.tfidf).ravel()
        if exclude:
            sims[list(exclude)] = -np.inf
        top_idx = np.argsort(sims)[::-1][:top_n]
        return [self.idx_to_isbn[i] for i in top_idx if np.isfinite(sims[i])]

    def predict_score(self, user_history: pd.DataFrame, isbn: str) -> float:
        recs = self.recommend(user_history, top_n=100)
        return 1.0 / (recs.index(isbn)+1) if isbn in recs else 0.0
