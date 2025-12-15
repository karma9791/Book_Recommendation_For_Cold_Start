from __future__ import annotations
import argparse
from pathlib import Path
from src.utils.config import load_config
from src.utils.seed import set_global_seed
from src.preprocessing.book_crossing import preprocess_book_crossing
from src.preprocessing.goodbooks import preprocess_goodbooks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["book_crossing","goodbooks"], required=True)
    ap.add_argument("--config", default="src/config/default.yaml")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(args.seed)

    out = Path(cfg["paths"]["processed_dir"]) / args.dataset
    out.mkdir(parents=True, exist_ok=True)

    if args.dataset == "book_crossing":
        preprocess_book_crossing(
            raw_dir=cfg["paths"]["raw"]["book_crossing_dir"],
            out_dir=out,
            age_min=cfg["preprocessing"]["age_min"],
            age_max=cfg["preprocessing"]["age_max"],
            year_min=cfg["preprocessing"]["year_min"],
            year_max=cfg["preprocessing"]["year_max"],
            min_user_ratings=cfg["preprocessing"]["min_user_ratings"],
            min_item_ratings=cfg["preprocessing"]["min_item_ratings"],
            tfidf_max_features=cfg["preprocessing"]["tfidf"]["max_features"],
            tfidf_ngram_range=tuple(cfg["preprocessing"]["tfidf"]["ngram_range"]),
        )
    else:
        preprocess_goodbooks(
            raw_dir=cfg["paths"]["raw"]["goodbooks_dir"],
            out_dir=out,
            min_user_ratings=cfg["preprocessing"]["min_user_ratings"],
            min_item_ratings=cfg["preprocessing"]["min_item_ratings"],
            tfidf_max_features=cfg["preprocessing"]["tfidf"]["max_features"],
            tfidf_ngram_range=tuple(cfg["preprocessing"]["tfidf"]["ngram_range"]),
        )

    print(f"Preprocessing complete: {out}")

if __name__ == "__main__":
    main()
