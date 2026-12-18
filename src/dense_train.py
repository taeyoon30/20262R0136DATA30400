import argparse
import json
import os
import random
import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss, MultipleNegativesRankingLoss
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
ap.add_argument("--miner_query_prefix", default="", help='prefix for reviews when --miner is E5')
ap.add_argument("--miner_doc_prefix", default="", help='prefix for items when --miner is E5')
ap.add_argument("--pseudo", default="", help="outputs/<file>.json from pseudo.py (self-training)")
ap.add_argument("--mini_batch", type=int, default=0, help=">0: CachedMNRL with this mini-batch size (large models)")
ap.add_argument("--pseudo_split", default="", help='"test": use only the test queries of --pseudo')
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
instances = []
for i in row:
    instances.append({"reviews": query_reviews(train[i]), "item_id": train[i]["item_id"]})
n_labeled = len(instances)

if args.pseudo:
    reviews_of = {}
    for q in train:
        reviews_of[q["query_id"]] = q
    for q in load_json(data_path("test_queries.json")):
        reviews_of[q["query_id"]] = q
    with open(os.path.join(OUT_DIR, f"{args.pseudo}.json")) as f:
        for p in json.load(f):
            if args.pseudo_split and p["split"] != args.pseudo_split:
                continue
            instances.append({"reviews": query_reviews(reviews_of[p["query_id"]]),
                              "item_id": p["item_id"]})
print(f"{n_labeled} labeled + {len(instances) - n_labeled} pseudo-labeled instance")

anchors = []
positives = []
for inst in instances:
    for r in inst["reviews"]:
        anchors.append(args.query_prefix+r)
        positives.append(args.doc_prefix+text[inst["item_id"]])
print(f"{len(anchors)} training pairs from {len(instances)} instance")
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
        item_texts.append(args.miner_doc_prefix+text[item["item_id"]])
    miner.max_seq_length = 256
    item_emb = miner.encode(item_texts, batch_size=256, convert_to_tensor=True,
                            normalize_embeddings=True, show_progress_bar=True).float()
    reviews = []
    for inst in instances:
        for r in inst["reviews"]:
            reviews.append(args.miner_query_prefix+r)
            
    miner.max_seq_length = 128
    q_emb = miner.encode(reviews, batch_size=256, convert_to_tensor=True,
                         normalize_embeddings=True, show_progress_bar=True).float()
    q_emb = torch.nn.functional.normalize(q_emb.view(len(instances), 5, -1).mean(dim=1), dim=-1)

    lo, hi = args.neg_ranks
    negatives = []
    for start in range(0, len(instances), 1024):
        top = (q_emb[start:start + 1024] @ item_emb.T).topk(hi + 1, dim=1).indices.tolist()
        for inst, top_row in zip(instances[start:start + 1024], top):
            pool = []
            for r in top_row:
                if item_ids[r] != inst["item_id"]:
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

if args.mini_batch > 0:
    l = CachedMultipleNegativesRankingLoss(model, mini_batch_size=args.mini_batch)
else:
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
