#!/usr/bin/env bash
# Full pipeline of the final submission (Kaggle public 0.8057).
#   steps 0-8  -> ds_lx  (LambdaMART + dual softmax, Kaggle 0.78084)
#   steps 9-13 -> ens_el15 (+ MIL, ELECTRA cross-encoder, second-level RRF)
#
# Before running:
#   1. put catalog.json, train_gold.json, test_queries.json,
#      category_taxonomy.txt in ./data
#   2. pip install -r requirements.txt
#   3. run from the repository root:  bash run.sh
#
# Each training step is skipped if its model folder already holds a saved model
# (config.json), so
#   - from scratch: start with an empty models/ folder (about 11 h on one L4 24GB)
#   - with our trained models: put the downloaded folders in models/ and only
#     the scoring / reranking steps run. If models/dense_e5st and models/dense_e5l
#     are present, the first full ranking and self-training (steps 4-5) are skipped.
# On a 16GB GPU, add --batch 32 to the dense_train.py lines if you get
# "CUDA out of memory" (results may then differ slightly).
set -euo pipefail
STUDENT_ID="${STUDENT_ID:-2022320160}"
mkdir -p outputs models
E5=(--query_prefix "query: " --doc_prefix "passage: ")   # trailing spaces matter

train_if_missing() {   # train_if_missing <model dir> <command...>
    if [ -f "$1/config.json" ]; then
        echo "== skip training, found $1"
    else
        shift
        echo "== $*"
        "$@"
    fi
}

# ---------- 0. dev split (2,000 dev / 18,000 train, seed 42) ----------
python src/split.py

# ---------- 1. sparse retrieval ----------
python src/bm25.py

# ---------- 2. bi-encoders (each one mines hard negatives for the next) ----------
train_if_missing models/dense_ft \
    python src/dense_train.py --out models/dense_ft
train_if_missing models/dense_hn \
    python src/dense_train.py --out models/dense_hn --hard_neg --miner models/dense_ft
train_if_missing models/dense_bb \
    python src/dense_train.py --base_model sentence-transformers/msmarco-bert-base-dot-v5 \
        --out models/dense_bb --hard_neg --miner models/dense_hn --epochs 3

# ---------- 3. cross-encoders (listwise LambdaLoss) ----------
train_if_missing models/ce \
    python src/ce_train.py --bi_model models/dense_ft --out models/ce
train_if_missing models/ce_rev12 \
    python src/ce_train.py --base_model cross-encoder/ms-marco-MiniLM-L12-v2 \
        --bi_model models/dense_hn --out models/ce_rev12 --per_review --max_len 256

# dense_bb candidates are used by both the first ranking and the final candidates
python src/dense.py --model models/dense_bb --tag dense_bb

# ---------- 4-5. first full ranking + self-training (skipped if dense_e5st and dense_e5l exist) ----------
if [ ! -f models/dense_e5st/config.json ] || [ ! -f models/dense_e5l/config.json ]; then
    train_if_missing models/dense_e5 \
        python src/dense_train.py --base_model intfloat/e5-base --out models/dense_e5 \
            --hard_neg --miner models/dense_bb --epochs 3 "${E5[@]}"

    # 4. first full ranking (used only to pick pseudo-labels)
    python src/dense.py --model models/dense_e5 --tag dense_e5 "${E5[@]}"
    python src/fuse.py --inputs bm25 dense_bb dense_e5 --weights 1 2 2 --out rrf_e5
    python src/ce_score.py --model models/ce --cand rrf_e5 --top 50 --out ce_e5
    python src/ce_score.py --model models/ce_rev12 --cand rrf_e5 --top 50 --per_review --max_len 256 --out cer12_e5
    python src/rerank_lgbm.py --model models/dense_e5 --cand rrf_e5 \
        --extra ce_e5 cer12_e5_max cer12_e5_mean "${E5[@]}" --out lgbm_e5
    python src/dual_softmax.py --cand lgbm_e5 --tau 2.0 --alpha 0.5 --out ds_e5

    # 5. self-training: most confident 20% of dev+test queries
    python src/pseudo.py --cand ds_e5 --frac 0.2
    train_if_missing models/dense_e5st \
        python src/dense_train.py --base_model intfloat/e5-base --out models/dense_e5st \
            --hard_neg --miner models/dense_bb --epochs 3 --pseudo pseudo "${E5[@]}"
    train_if_missing models/dense_e5l \
        python src/dense_train.py --base_model intfloat/e5-large --out models/dense_e5l \
            --hard_neg --miner models/dense_bb --epochs 2 --lr 1e-5 --mini_batch 16 \
            --pseudo pseudo "${E5[@]}"
else
    echo "== skip first ranking and self-training, found models/dense_e5st and models/dense_e5l"
fi

# ---------- 6. final candidates ----------
python src/dense.py --model models/dense_e5st --tag dense_e5st "${E5[@]}"
python src/dense.py --model models/dense_e5l --tag dense_e5l "${E5[@]}"
python src/fuse.py --inputs bm25 dense_bb dense_e5st dense_e5l --weights 1 2 2 2 --out rrf_l

# ---------- 7. reranking features ----------
# per-review cross-encoder with negatives mined by dense_e5st (top 2 skipped)
train_if_missing models/ce_rev12e \
    python src/ce_train.py --base_model cross-encoder/ms-marco-MiniLM-L12-v2 \
        --bi_model models/dense_e5st --bi_query_prefix "query: " --bi_doc_prefix "passage: " \
        --neg_skip 2 --out models/ce_rev12e --per_review --max_len 256
python src/ce_score.py --model models/ce --cand rrf_l --top 50 --out ce_l
python src/ce_score.py --model models/ce_rev12 --cand rrf_l --top 50 --per_review --max_len 256 --out cer12_l
python src/ce_score.py --model models/ce_rev12e --cand rrf_l --top 50 --per_review --max_len 256 --out cer12e_l
python src/category.py --model models/dense_e5l "${E5[@]}" --cand rrf_l --out cat_l

# ---------- 8. LambdaMART (+ candidate-local IDF / number / color features) + dual softmax ----------
python src/rerank_lgbm.py --model models/dense_e5l --cand rrf_l \
    --extra ce_l cer12_l_max cer12_l_mean cer12e_l_max cer12e_l_mean cat_l_leaf cat_l_top \
    --lex2 "${E5[@]}" --out lgbm_lx
python src/dual_softmax.py --cand lgbm_lx --tau 2.0 --alpha 0.5 --out ds_lx

# ---------- 9. multi-instance (MIL) query encoders on frozen bi-encoder embeddings ----------
# small attention pooling over the 5 review embeddings + residual query adapter,
# trained in a few minutes; no weights are saved (fixed seed 42, retrained each run)
python src/mil.py --model models/dense_e5l "${E5[@]}" --cand rrf_l --out mil
python src/mil.py --model models/dense_e5st "${E5[@]}" --cand rrf_l --out mil_st
python src/mil.py --model models/dense_bb --cand rrf_l --out mil_bb

# ---------- 10. LambdaMART with the MIL score as an extra feature ----------
python src/rerank_lgbm.py --model models/dense_e5l --cand rrf_l \
    --extra ce_l cer12_l_max cer12_l_mean cer12e_l_max cer12e_l_mean cat_l_leaf cat_l_top mil_c \
    --lex2 "${E5[@]}" --out lgbm_mil
python src/dual_softmax.py --cand lgbm_mil --tau 2.0 --alpha 0.5 --out ds_mil

# ---------- 11. ELECTRA-base cross-encoder (5 reviews concatenated, 512 tokens) ----------
train_if_missing models/ce_el \
    python src/ce_train.py --base_model google/electra-base-discriminator \
        --bi_model models/dense_e5st --bi_query_prefix "query: " --bi_doc_prefix "passage: " \
        --neg_skip 2 --batch 8 --max_len 512 --query_words 300 --out models/ce_el
python src/ce_score.py --model models/ce_el --cand rrf_l --top 50 --batch 64 \
    --max_len 512 --query_words 300 --out ce_el

# ---------- 12. second-level weighted RRF: ds_mil (weight 5) + 11 lists, k = 10 ----------
python src/fuse2.py --base ds_mil --base_w 5 --k 10 \
    --others dense_e5l dense_bb ce_l cer12e_l_max bm25 cer12_l_max dense_e5st mil mil_st mil_bb ce_el \
    --other_ws 1 1 1 1 1 1 1 1 1 1 1.5 --out ens_el15

# ---------- 13. submission ----------
python src/make_submission.py outputs/ens_el15_test.json "${STUDENT_ID}_final.csv"
echo "done: ${STUDENT_ID}_final.csv"
