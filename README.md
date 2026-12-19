# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of one product, retrieve the product from a 50,000-item catalog
(top 10, Recall@10).

**Final result: Kaggle public Recall@10 0.8057** (dev Recall@10 0.7510 on our 2,000-query split).
Student ID 2022320160 · Report: see LMS (PDF)

## Pipeline

```
BM25 + 3 fine-tuned bi-encoders (dense_bb, dense_e5st, dense_e5l)
  -> RRF 1:2:2:2, top 100 candidates
  -> features: 3 MiniLM cross-encoders, label-GCN category, lexical + cosine, MIL query encoder
  -> LambdaMART (dev, 5-fold) -> dual softmax                         = ds_mil
  -> second-level weighted RRF: ds_mil x5 + 11 ranked lists
     (4 retrievers, 3 MIL lists, 3 MiniLM CEs, ELECTRA CE x1.5)      = ens_el15
  -> 2022320160_final.csv
```

| run.sh step | What it does | Output tag |
|---|---|---|
| 0 | dev split (2,000 dev / 18,000 train, seed 42) | `outputs/split.json` |
| 1 | BM25 | `bm25` |
| 2 | bi-encoder cascade: dense_ft -> dense_hn -> dense_bb (hard negatives) | `dense_bb` |
| 3 | MiniLM cross-encoders ce, ce_rev12 (LambdaLoss) | |
| 4-5 | first ranking, pseudo-labels (top 20%), dense_e5st, dense_e5l | `outputs/pseudo.json` |
| 6 | final candidates: RRF of bm25, dense_bb, dense_e5st, dense_e5l | `rrf_l` |
| 7 | ce_rev12e, cross-encoder scores, category GCN | `ce_l`, `cer12_l`, `cer12e_l`, `cat_l` |
| 8 | LambdaMART + dual softmax (Kaggle 0.78084) | `ds_lx` |
| 9 | MIL query encoders on dense_e5l, dense_e5st, dense_bb | `mil`, `mil_st`, `mil_bb` |
| 10 | LambdaMART with the MIL feature + dual softmax | `ds_mil` |
| 11 | ELECTRA-base cross-encoder | `ce_el` |
| 12 | second-level weighted RRF | `ens_el15` |
| 13 | submission file | `2022320160_final.csv` |

## How to reproduce

### 1. Environment

Tested on Google Colab with one NVIDIA L4 (24 GB) or A100, Python 3.

```bash
git clone https://github.com/taeyoon30/20262R0136DATA30400.git
cd 20262R0136DATA30400
pip install -r requirements.txt
```

`sentence-transformers` must be **6.3.0**: models saved with it cannot be loaded by 5.x.

### 2. Data

Put the four provided files in `data/` (they are not included in this repository):

```
data/catalog.json
data/train_gold.json
data/test_queries.json
data/category_taxonomy.txt
```

### 3a. Run from scratch (about 11 h on one L4)

```bash
bash run.sh
```

Every model is trained from the provided data only. The result is written to
`2022320160_final.csv` in the repository root.

### 3b. Run with our trained models (about 2-3 h)

Download the trained models from Google Drive:
https://drive.google.com/drive/folders/1GrXU0IubolaJFj-uxDhFc92v2-64wc7i

Place the model folders in `models/` so that each one has a `config.json`:

```
models/dense_bb/  models/dense_e5st/  models/dense_e5l/
models/ce/  models/ce_rev12/  models/ce_rev12e/  models/ce_el/
```

then run the same script:

```bash
bash run.sh
```

Each training step is skipped when its model folder already exists, so only
retrieval, scoring, MIL (a few minutes, retrained every run), LambdaMART and
fusion are executed. dense_ft and dense_hn are only needed to train the models
above and are not required for this path.

Optional download from the command line:

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1GrXU0IubolaJFj-uxDhFc92v2-64wc7i" -O models
```

(If gdown stops at its 50-file folder limit, download the folders from the browser instead.)

### Notes

- Random seeds are fixed to 42 for Python, NumPy and PyTorch (`src/utils.py: set_seed`).
  GPU kernels are not fully deterministic, so retraining from scratch can shift
  scores by about +/-0.01. Path 3b reproduces the submitted result most closely.
- On a 16 GB GPU, add `--batch 32` to the `dense_train.py` lines if you get
  "CUDA out of memory".
- Intermediate rankings are saved in `outputs/` as `<tag>_dev.json` / `<tag>_test.json`;
  logs can be written with `bash run.sh 2>&1 | tee logs/run.log`.

## Data and model compliance

- Only the provided data is used. Test reviews are used only through self-training
  (pseudo-labels from our own model), which the project rules allow.
- **No external LLM API is called** (0 calls), so no prompt/output files are attached.
- Public pretrained checkpoints (none fine-tuned on Amazon product data):

| Checkpoint | Used for | Training data |
|---|---|---|
| sentence-transformers/msmarco-distilbert-cos-v5 | dense_ft, dense_hn | MS MARCO |
| sentence-transformers/msmarco-bert-base-dot-v5 | dense_bb | MS MARCO |
| intfloat/e5-base, intfloat/e5-large | dense_e5, dense_e5st, dense_e5l | CCPairs; MS MARCO, NQ, NLI |
| cross-encoder/ms-marco-MiniLM-L6-v2, -L12-v2 | ce, ce_rev12, ce_rev12e | MS MARCO |
| google/electra-base-discriminator | ce_el | Wikipedia + BookCorpus |

## Repository layout

```
run.sh              full pipeline (steps 0-13)
requirements.txt
src/
  utils.py          data loading, seed, evaluation
  split.py          dev split
  bm25.py           BM25 retrieval
  dense_train.py    bi-encoder fine-tuning (MNRL, hard negatives, pseudo-labels)
  dense.py          dense retrieval
  fuse.py           first-level RRF
  pseudo.py         self-training pseudo-labels
  ce_train.py       cross-encoder training (LambdaLoss)
  ce_score.py       cross-encoder scoring
  category.py       label-GCN category classifier
  mil.py            multi-instance query encoder
  rerank_lgbm.py    LambdaMART reranker
  dual_softmax.py   hubness correction
  fuse2.py          second-level weighted RRF
  make_submission.py
  analyze.py, analyze_rescue.py, bootstrap.py   analyses in the report (not needed to reproduce)
```
