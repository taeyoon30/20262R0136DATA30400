# DATA304 Final Project — Review-to-Product Matching

# Setup
```bash
pip install -r requirements.txt
mkdir -p data   # put catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt here
```
Tested on Amazon SageMaker AI `ml.g6.2xlarge`.

# Reproduce
```bash
 bash run.sh
```
outputs `2022320160_final.csv` (for kaggle submission)

# Steps
| Script | What it does |
|---|---|
| `src/explore.py` | Data inspection (field emptiness, train-gold uniqueness, review lengths, categories) |
| `src/split.py` | Holds out 2,000 train instances as a local dev set (seed 42) |
| `src/bm25.py` | BM25 over catalog; reports dev Recall@{1,10,50,100}; saves top-100 candidates |
| `src/make_submission.py` | Writes the Kaggle CSV (top-10 distinct ids per query) |
