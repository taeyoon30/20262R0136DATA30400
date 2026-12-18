import argparse
import json
import os
import random
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import (CrossEncoder, CrossEncoderTrainer,
                                                 CrossEncoderTrainingArguments)
from sentence_transformers.cross_encoder.losses import LambdaLoss

from utils import OUT_DIR, data_path, item_text, load_json, query_reviews, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--base_model", default="cross-encoder/ms-marco-MiniLM-L6-v2")
ap.add_argument("--bi_model", default="models/dense_ft", help="used to mine hard negatives")
ap.add_argument("--out", default="models/ce")
ap.add_argument("--n_neg", type=int, default=7)
ap.add_argument("--neg_pool", type=int, default=30)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--batch", type=int, default=16, help="queries per batch (each has 1+n_neg docs)")
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--query_words", type=int, default=200)
ap.add_argument("--per_review", action="store_true", help="one training list per review instead of per instance")
ap.add_argument("--review_words", type=int, default=150)
ap.add_argument("--bi_query_prefix", default="", help='prefix for reviews when --bi_model is E5, e.g. "query: "')
ap.add_argument("--bi_doc_prefix", default="", help='prefix for items when --bi_model is E5, e.g. "passage: "')
ap.add_argument("--neg_skip", type=int, default=0, help="skip this many top non-gold items (near-duplicates)")
ap.add_argument("--pseudo", default="", help="outputs/<file>.json from pseudo.py; only its test queries are added")
args = ap.parse_args()

set_seed(42)
rng = random.Random(42)
use_gpu = torch.cuda.is_available()
device = "cuda" if use_gpu else "cpu"

catalog = load_json(data_path("catalog.json"))
train = load_json(data_path("train_gold.json"))
with open(os.path.join(OUT_DIR, "split.json")) as f:
    split = json.load(f)

item_ids = []
item_texts = []
for item in catalog:
    item_ids.append(item["item_id"])
    item_texts.append(item_text(item))
text_of = {}
for iid, text in zip(item_ids, item_texts):
    text_of[iid] = text

def ce_query(q):
    words = " ".join(query_reviews(q)).split()
    return " ".join(words[: args.query_words])


instances = []
for i in split["train"]:
    instances.append(train[i])
n_labeled = len(instances)
if args.pseudo:
    test_of = {}
    for q in load_json(data_path("test_queries.json")):
        test_of[q["query_id"]] = q
    with open(os.path.join(OUT_DIR, f"{args.pseudo}.json")) as f:
        for p in json.load(f):
            if p["split"] != "test":
                continue
            instances.append({"reviews": test_of[p["query_id"]]["reviews"], "item_id": p["item_id"]})
print(f"{n_labeled} labeled + {len(instances) - n_labeled} pseudo-labeled instances")    

bi = SentenceTransformer(args.bi_model, device=device)
if use_gpu:
    bi.half()
bi.max_seq_length = 256
bi_item=[]
for t in item_texts:
    bi_item.append(args.bi_doc_prefix+t)
item_emb = bi.encode(bi_item, batch_size=256, convert_to_tensor=True,
                     normalize_embeddings=True, show_progress_bar=True)
reviews = []
for q in instances:
    for r in query_reviews(q):
        reviews.append(args.bi_query_prefix+r)
bi.max_seq_length = 128
q_emb = bi.encode(reviews, batch_size=256, convert_to_tensor=True,
                  normalize_embeddings=True, show_progress_bar=True)
q_emb = torch.nn.functional.normalize(q_emb.view(len(instances), 5, -1).float().mean(dim=1), dim=-1)

queries = []
docs = []
labels = []
for start in range(0, len(instances), 1024):
    chunk = instances[start:start + 1024]
    top = (q_emb[start:start + 1024] @ item_emb.float().T).topk(args.neg_skip + args.neg_pool + 1, dim=1).indices
    for q, row in zip(chunk, top.tolist()):
        pool = []
        for r in row:
            if item_ids[r] != q["item_id"]:
                pool.append(item_ids[r])
        negs = rng.sample(pool[args.neg_skip: args.neg_skip + args.neg_pool], args.n_neg)
        doc_list = [text_of[q["item_id"]]]
        label_list = [1]
        for n in negs:
            doc_list.append(text_of[n])
            label_list.append(0)
        if args.per_review:
            for r in query_reviews(q):
                queries.append(" ".join(r.split()[: args.review_words]))
                docs.append(doc_list)
                labels.append(label_list)
        else:
            queries.append(ce_query(q))
            docs.append(doc_list)
            labels.append(label_list)    
del bi, item_emb, q_emb
if use_gpu:
    torch.cuda.empty_cache()
print(f"{len(queries)} training lists, {1 + args.n_neg} docs each")

dataset = Dataset.from_dict({"query": queries, "docs": docs, "labels": labels})
model = CrossEncoder(args.base_model, num_labels=1, max_length=args.max_len, device=device)
loss = LambdaLoss(model)

train_args = CrossEncoderTrainingArguments(
    output_dir=os.path.join(args.out, "checkpoints"),
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch,
    learning_rate=args.lr,
    warmup_ratio=0.1,
    fp16=use_gpu,
    logging_steps=100,
    save_strategy="epoch",
    save_total_limit=1,
    seed=42,
    data_seed=42,
    report_to="none",
)
trainer = CrossEncoderTrainer(model=model, args=train_args, train_dataset=dataset, loss=loss)
trainer.train()
model.save(args.out)
print("saved model to", args.out)
