import argparse
import json
import os
import time
import torch
from sentence_transformers.cross_encoder import CrossEncoder

from utils import OUT_DIR, data_path, item_text, load_json, query_reviews, recall_at_k, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/ce")
ap.add_argument("--cand", default="rrf")
ap.add_argument("--top", type=int, default=50, help="how many candidates to rescore")
ap.add_argument("--out", default="ce")
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--query_words", type=int, default=200)
ap.add_argument("--per_review", action="store_true")
ap.add_argument("--review_words", type=int, default=150)
ap.add_argument("--start", type=int, default=0, help="score candidates from this rank (0-based); use with merge_lists.py")
args = ap.parse_args()

set_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

catalog = load_json(data_path("catalog.json"))
train = load_json(data_path("train_gold.json"))
test = load_json(data_path("test_queries.json"))
with open(os.path.join(OUT_DIR, "split.json")) as f:
    split = json.load(f)

text_of = {}
for item in catalog:
    text_of[item["item_id"]] = item_text(item)

model = CrossEncoder(args.model, max_length=args.max_len, device=device)

def ce_query(q):
    words = " ".join(query_reviews(q)).split()
    return " ".join(words[: args.query_words])

def score(queries, name):
    with open(os.path.join(OUT_DIR, f"{args.cand}_{name}.json")) as f:
        cand = {}
        for r in json.load(f):
            cand[r["query_id"]] = r["item_ids"]

    n_rev=5 if args.per_review else 1
    pairs = []
    for q in queries:
        if args.per_review:
            texts = []
            for r in query_reviews(q):
                texts.append(" ".join(r.split()[: args.review_words]))
        else:        
            texts = [ce_query(q)]
        for iid in cand[q["query_id"]][args.start: args.top]:
            for t in texts:
                pairs.append((t, text_of[iid]))

    t0 = time.time()
    if device == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            scores = model.predict(pairs, batch_size=args.batch, show_progress_bar=True)
    else:
        scores = model.predict(pairs, batch_size=args.batch, show_progress_bar=True)
    print(f"[{name}] scored {len(pairs)} pairs in {time.time() - t0:.1f}s")
    aggs = ["max", "mean"] if args.per_review else ["single"]
    rows = {}
    reranked = {}
    for a in aggs:
        rows[a] = []
        reranked[a] = []
    pos = 0
    for q in queries:
        top_ids = cand[q["query_id"]][args.start: args.top]
        per_agg = {}
        for a in aggs:
            per_agg[a] = [] 
        for iid in top_ids:
            vals = []
            for _ in range(n_rev):
                vals.append(float(scores[pos]))
                pos += 1
            if args.per_review:
                per_agg["max"].append((max(vals), iid))
                per_agg["mean"].append((sum(vals) / len(vals), iid))
            else:
                per_agg["single"].append((vals[0], iid))
        for a in aggs:
            scored = per_agg[a]
            scored.sort(key=lambda x: x[0], reverse=True)
            ids = []
            scs = []
            for sc, iid in scored:
                ids.append(iid)
                scs.append(sc)
            rows[a].append({"query_id": q["query_id"], "item_ids": ids, "scores": scs})
            reranked[a].append(ids + cand[q["query_id"]][args.top:])

    for a in aggs:
        tag = args.out if a == "single" else f"{args.out}_{a}"
        path = os.path.join(OUT_DIR, f"{tag}_{name}.json")
        with open(path, "w") as f:
            json.dump(rows[a], f)
        print("saved", path)
    return reranked, cand

dev = []
gold = []
for i in split["dev"]:
    dev.append(train[i])
    gold.append(train[i]["item_id"])
dev_ranked, dev_cand = score(dev, "dev")
before = []
for q in dev:
    before.append(dev_cand[q["query_id"]])
for a, ranked in dev_ranked.items():
    print(f"-- aggregation: {a}")
    for k in (1, 5, 10, 50):
        print(f"[dev] R@{k:<3d} candidates {recall_at_k(before, gold, k):.4f}"
              f"  ->  cross-encoder {recall_at_k(ranked, gold, k):.4f}")

score(test, "test")
