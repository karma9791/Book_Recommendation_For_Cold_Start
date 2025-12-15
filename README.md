# Hybrid Recommender System Package (Thesis Companion)

This repository contains the full, reproducible codebase for the Master’s thesis:
**Hybrid Recommender System for Cold-Start Book Recommendation**.

It includes:
- Data ingestion for **Book-Crossing**, **Goodbooks**, and optional **demographic data**
- A preprocessing pipeline (cleaning, missing values, encoding, normalization)
- Baseline models:
  - Collaborative Filtering (memory-based kNN)
  - Collaborative Filtering (matrix factorization, optional Surprise)
  - Content-Based Filtering (TF-IDF + metadata features)
  - Demographic-Based Recommendation (clustering + group popularity)
- Hybrid model (weighted fusion of baseline scores)
- Evaluation scripts and metrics (Precision@K, Recall@K, nDCG@K, coverage, diversity)
- Config-driven runs, reproducible seeds

> **Note:** Datasets are not bundled. Put raw files into `data/raw/...` as described below.

## Setup
```bash
python -m venv .venv
# activate your venv
pip install -r requirements.txt
```

## Data Layout

### Book-Crossing
Place files in `data/raw/book_crossing/`:
- `BX-Users.csv`
- `BX-Books.csv`
- `BX-Book-Ratings.csv`

### Goodbooks
Place files in `data/raw/goodbooks/`:
- `ratings.csv`
- `books.csv`

### Optional external demographics
Place `user_demographics.csv` in `data/raw/demographics/`.

## Quickstart
```bash
python scripts/run_preprocessing.py --dataset book_crossing --seed 42
python scripts/train_baseline.py --dataset book_crossing --model cf_knn --seed 42
python scripts/train_baseline.py --dataset book_crossing --model cbf_tfidf --seed 42
python scripts/train_baseline.py --dataset book_crossing --model demographic --seed 42
python scripts/train_hybrid.py --dataset book_crossing --seed 42
```

Outputs:
- processed data: `data/processed/<dataset>/...`
- model artifacts: `artifacts/<dataset>/...`
