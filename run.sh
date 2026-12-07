#!/usr/bin/env bash
# Full pipeline. Put catalog.json, train_gold.json, test_queries.json,
# category_taxonomy.txt in ./data before running.
set -euo pipefail
STUDENT_ID="${STUDENT_ID:-STUDENTID}"
mkdir -p outputs

python src/split.py
python src/dense_train.py --out models/dense_ft
python src/dense.py --model models/dense_ft --tag dense_ft
python src/make_submission.py outputs/dense_ft_test.json "${STUDENT_ID:-2022320160}_final.csv"
