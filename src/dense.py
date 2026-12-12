import argparse
import json
import os
import time

import torch
from sentence_transformers import SentenceTransformer

from utils import OUT_DIR, data_path, item_text, load_json, query_reviews, recall_at_k, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="sentence-transformers/msmarco-distilbert-cos-v5")
ap.add_argument("--tag", default="dense_zs", help="prefix of the output files")
ap.add_argument("--k", type=int, default=100)
ap.add_argument("--exclude_train", action="store_true")
ap.add_argument("--only_train", action="store_true", help='diagnostic: keep only train gold items as candidate')
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--item_max_len", type=int, default=256)
ap.add_argument("--review_max_len", type=int, default=128)
ap.add_argument("--train_bonus", type=float, default=0.0, help='added to the score of every train-gold item')
ap.add_argument("--query_prefix", default="", help='e.g. "query: " for E5 models')
ap.add_argument("--doc_prefix", default="", help='e.g. "passage: " for E5 models')
args = ap.parse_args()

set_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

catalog = load_json(data_path("catalog.json"))
train = load_json(data_path("train_gold.json"))
test = load_json(data_path("test_queries.json"))
with open(os.path.join(OUT_DIR, "split.json")) as f:
    split = json.load(f)
model = SentenceTransformer(args.model, device=device)
if device == "cuda":
    model.half()

def encode(texts, max):
    model.max_seq_length = max
    return model.encode(texts, batch_size=args.batch, convert_to_tensor=True,
                        normalize_embeddings=True, show_progress_bar=True)

id = []
text = []
for item in catalog:
    id.append(item["item_id"])
    text.append(args.doc_prefix+item_text(item))

t0 = time.time()
item_emb = encode(text, args.item_max_len)
print(f"encoded {len(id)} items in {time.time() - t0:.1f}s")

row = {}
for r, i in enumerate(id):
    row[i] = r


def encode_queries(queries):
    
    reviews = []
    for q in queries:
        for r in query_reviews(q):
            reviews.append(args.query_prefix+r)
    emb = encode(reviews, args.review_max_len)
    emb = emb.view(len(queries), 5, -1).mean(dim=1)
    return torch.nn.functional.normalize(emb, dim=-1)

bonus_cols = []
for q in train:
    bonus_cols.append(row[q["item_id"]])
bonus_cols = torch.tensor(bonus_cols, device=item_emb.device)

def retrieve(queries, banned=None):
    q_emb = encode_queries(queries)
    mask = torch.zeros(len(id), dtype=torch.bool, device=item_emb.device)
    if args.only_train:
        mask = torch.ones(len(id), dtype=torch.bool, device=item_emb.device)
        for q in train:
            mask[row[q["item_id"]]] = False
    if banned:
        rows = []
        for i in banned:
            rows.append(row[i])
        mask[rows] = True

    all_id = []
    all_score = []
    for s in range(0, len(queries), 1024):
        scores = q_emb[s:s + 1024] @ item_emb.T
        scores = scores.float()
        if args.train_bonus > 0:
            scores[:, bonus_cols] += args.train_bonus
        scores[:, mask] = float("-inf")
        top_s, top_i = scores.topk(args.k, dim=1)
        for s_row, i_row in zip(top_s.tolist(), top_i.tolist()):
            ids = []
            for i in i_row:
                ids.append(id[i])
            all_id.append(ids)
            all_score.append(s_row)
    return all_id, all_score

dev = []
for i in split["dev"]:
    dev.append(train[i])

banned_dev = None
if args.exclude_train:
    banned_dev = set()
    for i in split["train"]:
        banned_dev.add(train[i]["item_id"])

dev_ids, dev_scores = retrieve(dev, banned_dev)
gold = []
for q in dev:
    gold.append(q["item_id"])
for k in (1, 10, 50, 100):
    if k <= args.k:
        print(f"[dev] Recall@{k}: {recall_at_k(dev_ids, gold, k):.4f}")

ban_test = None
if args.exclude_train:
    ban_test = set()
    for q in train:
        ban_test.add(q["item_id"])

t0 = time.time()
test_ids, test_scores = retrieve(test, ban_test)
print(f"[test] retrieved in {time.time() - t0:.1f}s")


def save(name, query, id, score):
    rows = []
    for q, i, s in zip(query, id, score):
        rows.append({"query_id": q["query_id"], "item_ids": i, "scores": s})
    path = os.path.join(OUT_DIR, f"{tag}_{name}.json")
    with open(path, "w") as f:
        json.dump(rows, f)
    print("saved", path)


tag = args.tag + ("_excl" if args.exclude_train else "")
save("dev", dev, dev_ids, dev_scores)
save("test", test, test_ids, test_scores)
