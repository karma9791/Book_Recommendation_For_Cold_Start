from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from src.utils.config import load_config
from src.utils.seed import set_global_seed
from src.models.hybrid.hybrid_fusion import HybridRecommender, HybridConfig

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["book_crossing"], required=True)
    ap.add_argument("--config", default="src/config/default.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top_n", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(args.seed)

    processed = Path(cfg["paths"]["processed_dir"]) / args.dataset
    artifacts = Path(cfg["paths"]["artifacts_dir"]) / args.dataset
    artifacts.mkdir(parents=True, exist_ok=True)

    ratings = pd.read_parquet(processed / "ratings.parquet")
    books = pd.read_parquet(processed / "books.parquet")
    users = pd.read_parquet(processed / "users.parquet")
    all_items = books["isbn"].tolist()
    item_index = {isbn:i for i,isbn in enumerate(all_items)}

    cf = joblib.load(artifacts / "cf_knn.joblib")
    cbf = joblib.load(artifacts / "cbf_tfidf.joblib")
    demo = joblib.load(artifacts / "demographic.joblib")

    hybrid = HybridRecommender(HybridConfig(**cfg["models"]["hybrid"]))

    out = []
    sample_users = users["user_id"].sample(n=min(200, len(users)), random_state=args.seed).tolist()
    for u in sample_users:
        uh = ratings[ratings["user_id"] == u][["isbn","rating"]]
        seen = set(uh["isbn"].map(item_index).dropna().astype(int).tolist())

        cf_scores = np.array([cf.predict_score(u, isbn) for isbn in all_items], dtype=float)
        cbf_scores = np.array([cbf.predict_score(uh, isbn) for isbn in all_items], dtype=float)
        demo_scores = np.array([demo.predict_score(u, isbn) for isbn in all_items], dtype=float)

        fused = hybrid.fuse(cf_scores, cbf_scores, demo_scores)
        recs = hybrid.rank_items(fused, all_items, top_n=args.top_n, exclude=seen)
        out.append({"user_id": u, "recommendations": recs})

    pd.DataFrame(out).to_parquet(artifacts / "hybrid_recommendations.parquet", index=False)
    joblib.dump(hybrid, artifacts / "hybrid_fusion.joblib")
    print("Hybrid run complete.")

if __name__ == "__main__":
    main()
