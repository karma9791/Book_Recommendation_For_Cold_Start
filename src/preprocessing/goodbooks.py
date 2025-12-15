from __future__ import annotations
from pathlib import Path
from typing import Dict
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse
import joblib

def preprocess_goodbooks(raw_dir: str | Path,
                         out_dir: str | Path,
                         min_user_ratings: int = 3,
                         min_item_ratings: int = 2,
                         tfidf_max_features: int = 5000,
                         tfidf_ngram_range: tuple[int,int] = (1,2)) -> Dict[str, str]:
    raw_dir = Path(raw_dir); out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ratings = pd.read_csv(raw_dir / "ratings.csv")
    books = pd.read_csv(raw_dir / "books.csv")

    ratings = ratings.rename(columns={"book_id":"book_id","user_id":"user_id","rating":"rating"})
    books = books.rename(columns={"book_id":"book_id","title":"title","authors":"authors"})
    books["text"] = (books["title"].fillna("") + " " + books["authors"].fillna("")).astype(str)

    # filter sparse
    user_counts = ratings["user_id"].value_counts()
    item_counts = ratings["book_id"].value_counts()
    ratings = ratings[ratings["user_id"].isin(user_counts[user_counts >= min_user_ratings].index)]
    ratings = ratings[ratings["book_id"].isin(item_counts[item_counts >= min_item_ratings].index)]
    books = books[books["book_id"].isin(ratings["book_id"].unique())].copy()

    vectorizer = TfidfVectorizer(max_features=tfidf_max_features, ngram_range=tfidf_ngram_range)
    tfidf = vectorizer.fit_transform(books["text"].values)
    sparse.save_npz(out_dir / "item_tfidf.npz", tfidf)

    enc = OneHotEncoder(handle_unknown="ignore")
    meta = enc.fit_transform(books[["authors"]])
    sparse.save_npz(out_dir / "item_meta_onehot.npz", meta)

    books.to_parquet(out_dir / "books.parquet", index=False)
    ratings.to_parquet(out_dir / "ratings.parquet", index=False)

    (out_dir / "vectorizer").mkdir(exist_ok=True)
    joblib.dump(vectorizer, out_dir / "vectorizer/tfidf_vectorizer.joblib")
    joblib.dump(enc, out_dir / "vectorizer/meta_onehot_encoder.joblib")

    return {"books": str(out_dir / "books.parquet"),
            "ratings": str(out_dir / "ratings.parquet"),
            "item_tfidf": str(out_dir / "item_tfidf.npz"),
            "item_meta_onehot": str(out_dir / "item_meta_onehot.npz")}
