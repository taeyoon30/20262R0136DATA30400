import argparse
import json
import os
import random
import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from utils import OUT_DIR, data_path, item_text, load_json, query_reviews, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--base_model", default="sentence-transformers/msmarco-distilbert-cos-v5")
ap.add_argument("--out", default="models/dense_ft")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--max_len", type=int, default=256) 
ap.add_argument("--all_train", action="store_true", help="also train on the dev split")
ap.add_argument("--hard_neg", action="store_true")
ap.add_argument("--miner", default="models/dense_ft", help="model used to mine hard negatives")
ap.add_argument("--neg_ranks", nargs=2, type=int, default=[3, 30], help="sample negatives from these ranks (1-based, gold removed)")
ap.add_argument("--query_prefix", default="", help='e.g. "query: " for E5 models')
ap.add_argument("--doc_prefix", default="", help='e.g. "passage: " for E5 models')
ap.add_argument("--pseudo", default="", help="outputs/<file>.json from pseudo.py (self-training)")
args = ap.parse_args()

set_seed(42)
use_gpu = torch.cuda.is_available()

catalog = load_json(data_path("catalog.json"))
train = load_json(data_path("train_gold.json"))
with open(os.path.join(OUT_DIR, "split.json")) as f:
    split = json.load(f)

text = {}
for item in catalog:
    text[item["item_id"]] = item_text(item)

row = split["train"] + (split["dev"] if args.all_train else [])
anchors = []
positives = []
for i in row:
    q = train[i]
    for r in query_reviews(q):
        anchors.append(args.query_prefix+r)
        positives.append(args.doc_prefix+text[q["item_id"]])
print(f"{len(anchors)} training pairs from {len(row)} instance")

columns = {"anchor": anchors, "positive": positives}
if args.hard_neg:
    rng = random.Random(42)
    device = "cuda" if use_gpu else "cpu"
    miner = SentenceTransformer(args.miner, device=device)
    if use_gpu:
        miner.half()
    item_ids = []
    item_texts = []
    for item in catalog:
        item_ids.append(item["item_id"])
        item_texts.append(text[item["item_id"]])
    miner.max_seq_length = 256
    item_emb = miner.encode(item_texts, batch_size=256, convert_to_tensor=True,
                            normalize_embeddings=True, show_progress_bar=True).float()
    reviews = []
    for i in row:
        for r in query_reviews(train[i]):
            reviews.append(r)
    miner.max_seq_length = 128
    q_emb = miner.encode(reviews, batch_size=256, convert_to_tensor=True,
                         normalize_embeddings=True, show_progress_bar=True).float()
    q_emb = torch.nn.functional.normalize(q_emb.view(len(row), 5, -1).mean(dim=1), dim=-1)

    lo, hi = args.neg_ranks
    negatives = []
    for start in range(0, len(row), 1024):
        top = (q_emb[start:start + 1024] @ item_emb.T).topk(hi + 1, dim=1).indices.tolist()
        for i, top_row in zip(row[start:start + 1024], top):
            pool = []
            for r in top_row:
                if item_ids[r] != train[i]["item_id"]:
                    pool.append(item_ids[r])
            pool = pool[lo - 1: hi]
            for _ in range(5):
                negatives.append(args.doc_prefix+text[rng.choice(pool)])
    assert len(negatives) == len(anchors)
    columns["negative"] = negatives
    del miner, item_emb, q_emb
    if use_gpu:
        torch.cuda.empty_cache()
    print(f"added {len(negatives)} hard negatives from ranks {lo}-{hi}")

dataset = Dataset.from_dict(columns)

model = SentenceTransformer(args.base_model)
model.max_seq_length = args.max_len
l = MultipleNegativesRankingLoss(model)

train_args = SentenceTransformerTrainingArguments(
    output_dir=os.path.join(args.out, "checkpoints"),
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch,
    learning_rate=args.lr,
    warmup_ratio=0.1,
    fp16=use_gpu,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    logging_steps=100,
    save_strategy="epoch",
    save_total_limit=1,
    seed=42,
    data_seed=42,
    report_to="none",
)

trainer = SentenceTransformerTrainer(model=model, args=train_args,
                                     train_dataset=dataset, loss=l)
trainer.train()
model.save(args.out)
print("saved model to", args.out)
