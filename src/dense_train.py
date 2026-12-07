import argparse
import json
import os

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
        anchors.append(r)
        positives.append(text[q["item_id"]])
print(f"{len(anchors)} training pairs from {len(row)} instance")

dataset = Dataset.from_dict({"anchor": anchors, "positive": positives})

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
