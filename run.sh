#!/usr/bin/env bash
# Full pipeline. Put catalog.json, train_gold.json, test_queries.json,
# category_taxonomy.txt in ./data before running.
set -euo pipefail
STUDENT_ID="${STUDENT_ID:-STUDENTID}"
mkdir -p outputs

python src/split.py
python src/bm25.py --exclude_train
python src/make_submission.py outputs/bm25_excl_test.json "${STUDENT_ID:-2022320160}_final.csv"
