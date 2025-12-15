from __future__ import annotations
from dataclasses import dataclass
from typing import List
import pandas as pd

@dataclass
class CFMFConfig:
    n_factors: int = 50
    n_epochs: int = 20
    lr_all: float = 0.005
    reg_all: float = 0.02

class CollaborativeFilteringMF:
    def __init__(self, config: CFMFConfig):
        self.config = config
        self.algo = None

    def fit(self, ratings: pd.DataFrame) -> None:
        try:
            from surprise import Dataset, Reader, SVD
        except ImportError as e:
            raise ImportError("Install scikit-surprise to use MF baseline.") from e

        reader = Reader(rating_scale=(1, 10))
        data = Dataset.load_from_df(ratings[["user_id","isbn","rating"]], reader)
        trainset = data.build_full_trainset()
        self.algo = SVD(n_factors=self.config.n_factors,
                        n_epochs=self.config.n_epochs,
                        lr_all=self.config.lr_all,
                        reg_all=self.config.reg_all)
        self.algo.fit(trainset)

    def predict_rating(self, user_id: int, isbn: str) -> float:
        return float(self.algo.predict(str(user_id), str(isbn)).est) if self.algo else 0.0

    def recommend(self, user_id: int, candidate_isbns: List[str], top_n: int = 10) -> List[str]:
        scores = [(isbn, self.predict_rating(user_id, isbn)) for isbn in candidate_isbns]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [isbn for isbn,_ in scores[:top_n]]
