from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import joblib
from src.utils.config import load_config
from src.utils.seed import set_global_seed
from src.models.baselines.cf_knn import CollaborativeFilteringKNN, CFKNNConfig
from src.models.baselines.cbf_tfidf import ContentBasedTFIDF, CBFConfig
from src.models.baselines.demographic import DemographicRecommender, DemographicConfig
from src.models.baselines.cf_mf import CollaborativeFilteringMF, CFMFConfig

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["book_crossing","goodbooks"], required=True)
    ap.add_argument("--model", choices=["cf_knn","cbf_tfidf","demographic","cf_mf"], required=True)
    ap.add_argument("--config", default="src/config/default.yaml")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(args.seed)

    processed = Path(cfg["paths"]["processed_dir"]) / args.dataset
    artifacts = Path(cfg["paths"]["artifacts_dir"]) / args.dataset
    artifacts.mkdir(parents=True, exist_ok=True)

    if args.dataset == "book_crossing":
        ratings = pd.read_parquet(processed / "ratings.parquet")
        books = pd.read_parquet(processed / "books.parquet")
        users = pd.read_parquet(processed / "users.parquet")
    else:
        ratings = pd.read_parquet(processed / "ratings.parquet").rename(columns={"book_id":"isbn"})
        books = pd.read_parquet(processed / "books.parquet").rename(columns={"book_id":"isbn"})
        users = None

    if args.model == "cf_knn":
        m = CollaborativeFilteringKNN(CFKNNConfig(**cfg["models"]["cf_knn"]))
        m.fit(ratings)
        joblib.dump(m, artifacts / "cf_knn.joblib")

    elif args.model == "cbf_tfidf":
        m = ContentBasedTFIDF(CBFConfig(tfidf_path=str(processed / "item_tfidf.npz"),
                                        books_path=str(processed / "books.parquet")))
        m.fit()
        joblib.dump(m, artifacts / "cbf_tfidf.joblib")

    elif args.model == "demographic":
        if users is None:
            raise ValueError("Demographic model needs user table (use Book-Crossing).")
        m = DemographicRecommender(DemographicConfig(**cfg["models"]["demographic"], random_state=args.seed))
        m.fit(users, ratings, top_n=500)
        joblib.dump(m, artifacts / "demographic.joblib")

    else:  # cf_mf
        m = CollaborativeFilteringMF(CFMFConfig(**cfg["models"]["cf_mf"]))
        m.fit(ratings)
        joblib.dump(m, artifacts / "cf_mf.joblib")

    print(f"Saved: {artifacts}")

if __name__ == "__main__":
    main()
