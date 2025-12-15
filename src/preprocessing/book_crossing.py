from __future__ import annotations
from pathlib import Path
from typing import Dict
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse
import joblib

def _extract_country(location: str) -> str:
    if pd.isna(location):
        return "Unknown"
    parts = [p.strip() for p in str(location).split(",") if p.strip()]
    return parts[-1] if parts else "Unknown"

def preprocess_book_crossing(raw_dir: str | Path,
                             out_dir: str | Path,
                             age_min: int = 5,
                             age_max: int = 100,
                             year_min: int = 1800,
                             year_max: int = 2025,
                             min_user_ratings: int = 3,
                             min_item_ratings: int = 2,
                             tfidf_max_features: int = 5000,
                             tfidf_ngram_range: tuple[int,int] = (1,2)) -> Dict[str, str]:
    raw_dir = Path(raw_dir); out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    users = pd.read_csv(raw_dir / "BX-Users.csv", sep=";", encoding="latin-1", on_bad_lines="skip")
    books = pd.read_csv(raw_dir / "BX-Books.csv", sep=";", encoding="latin-1", on_bad_lines="skip")
    ratings = pd.read_csv(raw_dir / "BX-Book-Ratings.csv", sep=";", encoding="latin-1", on_bad_lines="skip")

    users["Age"] = pd.to_numeric(users.get("Age"), errors="coerce")
    users.loc[(users["Age"] < age_min) | (users["Age"] > age_max), "Age"] = np.nan
    users["Age"] = users["Age"].fillna(users["Age"].median())
    users["AgeGroup"] = pd.cut(users["Age"], bins=[0,18,35,50,100], labels=["0-18","19-35","36-50","51+"])
    users["Country"] = users["Location"].apply(_extract_country)
    users = users.rename(columns={"User-ID":"user_id"})[["user_id","Age","AgeGroup","Country"]]

    books = books.rename(columns={
        "ISBN":"isbn",
        "Book-Title":"title",
        "Book-Author":"author",
        "Year-Of-Publication":"year",
        "Publisher":"publisher"
    })
    books["year"] = pd.to_numeric(books["year"], errors="coerce")
    books.loc[(books["year"] < year_min) | (books["year"] > year_max), "year"] = np.nan
    books["year"] = books["year"].fillna(books["year"].median())
    for col in ["title","author","publisher"]:
        books[col] = books[col].fillna("Unknown").astype(str).str.strip()
    books = books[["isbn","title","author","publisher","year"]].drop_duplicates("isbn")

    ratings = ratings.rename(columns={"User-ID":"user_id","ISBN":"isbn","Book-Rating":"rating"})
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce").fillna(0).astype(int)
    explicit = ratings[ratings["rating"] > 0].copy()

    user_counts = explicit["user_id"].value_counts()
    item_counts = explicit["isbn"].value_counts()
    keep_users = user_counts[user_counts >= min_user_ratings].index
    keep_items = item_counts[item_counts >= min_item_ratings].index
    explicit = explicit[explicit["user_id"].isin(keep_users) & explicit["isbn"].isin(keep_items)]

    books = books[books["isbn"].isin(explicit["isbn"].unique())].copy()
    users = users[users["user_id"].isin(explicit["user_id"].unique())].copy()

    users.to_parquet(out_dir / "users.parquet", index=False)
    books.to_parquet(out_dir / "books.parquet", index=False)
    explicit.to_parquet(out_dir / "ratings.parquet", index=False)

    books["text"] = (books["title"] + " " + books["author"] + " " + books["publisher"]).astype(str)
    vectorizer = TfidfVectorizer(max_features=tfidf_max_features, ngram_range=tfidf_ngram_range)
    tfidf = vectorizer.fit_transform(books["text"].values)
    sparse.save_npz(out_dir / "item_tfidf.npz", tfidf)

    books["year_bucket"] = pd.cut(books["year"], bins=[0,1950,1980,2000,2100],
                                  labels=["<1950","1950-1980","1980-2000",">2000"])
    enc = OneHotEncoder(handle_unknown="ignore")
    meta = enc.fit_transform(books[["author","publisher","year_bucket"]])
    sparse.save_npz(out_dir / "item_meta_onehot.npz", meta)

    (out_dir / "vectorizer").mkdir(exist_ok=True)
    joblib.dump(vectorizer, out_dir / "vectorizer/tfidf_vectorizer.joblib")
    joblib.dump(enc, out_dir / "vectorizer/meta_onehot_encoder.joblib")

    return {"users": str(out_dir / "users.parquet"),
            "books": str(out_dir / "books.parquet"),
            "ratings": str(out_dir / "ratings.parquet"),
            "item_tfidf": str(out_dir / "item_tfidf.npz"),
            "item_meta_onehot": str(out_dir / "item_meta_onehot.npz")}
