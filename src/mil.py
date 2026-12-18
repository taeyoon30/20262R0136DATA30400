import argparse
import copy
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import OUT_DIR, data_path, item_text, load_json, query_reviews, recall_at_k, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/dense_e5l")
ap.add_argument("--query_prefix", default="")
ap.add_argument("--doc_prefix", default="")
ap.add_argument("--cand", default="rrf_l")
ap.add_argument("--out", default="mil")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=512, help="training batch size (queries)")
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--temp", type=float, default=0.05, help="initial softmax temperature")
ap.add_argument("--enc_batch", type=int, default=256, help="encoding batch size")
ap.add_argument("--pseudo", default="", help="outputs/<file>.json from pseudo.py; only its test queries are added")
ap.add_argument("--review_drop", type=float, default=0.2,
                help="during training, hide each review with this probability (at least one kept)")
ap.add_argument("--item_adapt", action="store_true", help="also learn a residual adapter on the item side")
ap.add_argument("--pool", default="attn", choices=["attn", "mean"])
ap.add_argument("--adapter", default="full", choices=["full", "lowrank", "none"])
ap.add_argument("--rank", type=int, default=64, help="rank of the low-rank adapter")
ap.add_argument("--softmax", default="full", choices=["full", "inbatch"])
ap.add_argument("--cache", default="", help="file to save/load the frozen embeddings")
ap.add_argument("--compare", default="", help="tag of a list to compare top-10 sets with (e.g. mil)")
args = ap.parse_args()

set_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
print(f"variant: pool={args.pool} adapter={args.adapter} softmax={args.softmax} "
      f"review_drop={args.review_drop} item_adapt={args.item_adapt}")

catalog = load_json(data_path("catalog.json"))
train = load_json(data_path("train_gold.json"))
test = load_json(data_path("test_queries.json"))
with open(os.path.join(OUT_DIR, "split.json")) as f:
    split = json.load(f)

item_ids = []
item_texts = []
for item in catalog:
    item_ids.append(item["item_id"])
    item_texts.append(args.doc_prefix + item_text(item))
row_of = {}
for r, iid in enumerate(item_ids):
    row_of[iid] = r

train_queries = []
for i in split["train"]:
    train_queries.append(train[i])
n_labeled = len(train_queries)
if args.pseudo:
    test_of = {}
    for q in test:
        test_of[q["query_id"]] = q
    with open(os.path.join(OUT_DIR, f"{args.pseudo}.json")) as f:
        for p in json.load(f):
            if p["split"] != "test":
                continue
            train_queries.append({"reviews": test_of[p["query_id"]]["reviews"], "item_id": p["item_id"]})
print(f"{n_labeled} labeled + {len(train_queries) - n_labeled} pseudo-labeled training queries")

dev = []
for i in split["dev"]:
    dev.append(train[i])

t0 = time.time()
if args.cache and os.path.exists(args.cache):
    cached = torch.load(args.cache)
    if cached["model"] != args.model or cached["n_train"] != len(train_queries):
        raise SystemExit(f"cache {args.cache} was made with another model or training set; use another --cache file")
    item_emb = cached["item"].to(device).float()
    train_rev = cached["train"].to(device).float()
    dev_rev = cached["dev"].to(device).float()
    test_rev = cached["test"].to(device).float()
    print(f"loaded cached embeddings from {args.cache} in {time.time() - t0:.0f}s")
else:
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(args.model, device=device)
    if device == "cuda":
        encoder.half()

    def encode(texts, max_len):
        encoder.max_seq_length = max_len
        return encoder.encode(texts, batch_size=args.enc_batch, convert_to_tensor=True,
                              normalize_embeddings=True, show_progress_bar=True).float().clone()

    def encode_reviews(queries):
        reviews = []
        for q in queries:
            for r in query_reviews(q):
                reviews.append(args.query_prefix + r)
        return encode(reviews, 128).view(len(queries), 5, -1)

    item_emb = encode(item_texts, 256)
    train_rev = encode_reviews(train_queries)
    dev_rev = encode_reviews(dev)
    test_rev = encode_reviews(test)
    print(f"encoded everything in {time.time() - t0:.0f}s")
    del encoder
    if device == "cuda":
        torch.cuda.empty_cache()
    if args.cache:
        torch.save({"model": args.model, "n_train": len(train_queries),
                    "item": item_emb.half().cpu(), "train": train_rev.half().cpu(),
                    "dev": dev_rev.half().cpu(), "test": test_rev.half().cpu()}, args.cache)
        print("saved cache", args.cache)

train_y = []
for q in train_queries:
    train_y.append(row_of[q["item_id"]])
train_y = torch.tensor(train_y, device=device)
dev_gold = []
for q in dev:
    dev_gold.append(q["item_id"])

def zero_residual(dim, kind, rank):
    if kind == "none":
        return None
    if kind == "full":
        layer = nn.Linear(dim, dim)
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        return layer
    down = nn.Linear(dim, rank, bias=False)
    up = nn.Linear(rank, dim)
    nn.init.zeros_(up.weight)
    nn.init.zeros_(up.bias)
    return nn.Sequential(down, up)


class SetPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.att1 = None
        self.att2 = None
        if args.pool == "attn":
            self.att1 = nn.Linear(dim, args.hidden)
            self.att2 = nn.Linear(args.hidden, 1)
            # uniform attention before training
            nn.init.zeros_(self.att2.weight)
            nn.init.zeros_(self.att2.bias)
        self.adapt = zero_residual(dim, args.adapter, args.rank)
        self.item_adapt = zero_residual(dim, "full", args.rank) if args.item_adapt else None
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / args.temp)))

    def forward(self, r, mask=None):
        if self.att1 is not None:
            a = self.att2(torch.tanh(self.att1(r))).squeeze(-1)
        else:
            a = torch.zeros(r.shape[0], r.shape[1], device=r.device)
        if mask is not None:
            a = a.masked_fill(~mask, float("-inf"))
        a = torch.softmax(a, dim=1)
        q = (a.unsqueeze(-1) * r).sum(dim=1)
        if self.adapt is not None:
            q = q + self.adapt(q)
        return F.normalize(q, dim=-1), a

    def items(self, emb):
        if self.item_adapt is None:
            return emb
        return F.normalize(emb + self.item_adapt(emb), dim=-1)

def review_mask(n_rows):
    keep = torch.rand(n_rows, 5, device=device) >= args.review_drop
    forced = torch.randint(0, 5, (n_rows,), device=device)
    keep[torch.arange(n_rows, device=device), forced] = True
    return keep


@torch.no_grad()
def query_vectors(model, rev):
    model.eval()
    out = []
    att = []
    for s in range(0, len(rev), 4096):
        q, a = model(rev[s:s + 4096])
        out.append(q)
        att.append(a)
    return torch.cat(out), torch.cat(att)


@torch.no_grad()
def item_matrix(model):
    model.eval()
    return model.items(item_emb)


@torch.no_grad()
def retrieve(q_vecs, items, k=100):
    all_ids = []
    all_scores = []
    for s in range(0, len(q_vecs), 1024):
        scores = q_vecs[s:s + 1024] @ items.T
        top_s, top_i = scores.topk(k, dim=1)
        for s_row, i_row in zip(top_s.tolist(), top_i.tolist()):
            ids = []
            for i in i_row:
                ids.append(item_ids[i])
            all_ids.append(ids)
            all_scores.append(s_row)
    return all_ids, all_scores


def dev_recall(model):
    q, _ = query_vectors(model, dev_rev)
    ids, _ = retrieve(q, item_matrix(model))
    return recall_at_k(ids, dev_gold, 10), recall_at_k(ids, dev_gold, 100)

model = SetPool(item_emb.shape[1]).to(device)
r10, r100 = dev_recall(model)
print(f"[dev] mean pooling (before training): R@10 {r10:.4f}  R@100 {r100:.4f}")

opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
gen = torch.Generator(device="cpu").manual_seed(42)
best_r10 = r10
best_state = copy.deepcopy(model.state_dict())
patience_counter = 0
n = len(train_queries)
for epoch in range(1, args.epochs + 1):
    model.train()
    perm = torch.randperm(n, generator=gen)
    total = 0.0
    steps = 0
    for s in range(0, n, args.batch):
        b = perm[s:s + args.batch].to(device)
        mask = review_mask(len(b)) if args.review_drop > 0 else None
        q, _ = model(train_rev[b], mask)
        if args.softmax == "full":
            logits = model.log_scale.exp() * (q @ model.items(item_emb).T)
            target = train_y[b]
        else:
            logits = model.log_scale.exp() * (q @ model.items(item_emb[train_y[b]]).T)
            target = torch.arange(len(b), device=device)
        loss = F.cross_entropy(logits, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
        steps += 1
    r10, r100 = dev_recall(model)
    improved = r10 > best_r10
    print(f"[epoch {epoch}] loss {total / steps:.4f}  [dev] R@10 {r10:.4f}  R@100 {r100:.4f}"
          f"  temp {1.0 / model.log_scale.exp().item():.4f}{'  *' if improved else ''}")
    if improved:
        best_r10 = r10
        best_state = copy.deepcopy(model.state_dict())
        patience_counter = 0
    else:
        patience_counter += 1
    if patience_counter >= args.patience:
        print(f"[early stopping] no dev improvement for {args.patience} epochs")
        break

model.load_state_dict(best_state)
final_items = item_matrix(model)
dev_q, dev_att = query_vectors(model, dev_rev)
dev_ids, _ = retrieve(dev_q, final_items)
r10 = recall_at_k(dev_ids, dev_gold, 10)
r100 = recall_at_k(dev_ids, dev_gold, 100)
max_w = dev_att.max(dim=1).values.mean().item()
print(f"[dev] best set encoder: R@10 {r10:.4f}  R@100 {r100:.4f}")
print(f"[dev] attention: mean max weight {max_w:.3f} (uniform = 0.200)")

jac_text = "-"
if args.compare:
    with open(os.path.join(OUT_DIR, f"{args.compare}_dev.json")) as f:
        ref = {}
        for r in json.load(f):
            ref[r["query_id"]] = set(r["item_ids"][:10])
    total_j = 0.0
    for q, ids in zip(dev, dev_ids):
        a = set(ids[:10])
        b = ref[q["query_id"]]
        total_j += len(a & b) / len(a | b) if (a | b) else 0.0
    jac_text = f"{total_j / len(dev):.3f}"
    print(f"[dev] mean top-10 Jaccard with {args.compare}: {jac_text}")
print(f"[summary] {args.out:<12s} R@10 {r10:.4f}  R@100 {r100:.4f}  max_w {max_w:.3f}  jaccard {jac_text}")

def save(rows, name):
    path = os.path.join(OUT_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(rows, f)
    print("saved", path)


for queries, rev, name in ((dev, dev_rev, "dev"), (test, test_rev, "test")):
    q_vecs, _ = query_vectors(model, rev)

    ids, scores = retrieve(q_vecs, final_items)
    rows = []
    for q, i, s in zip(queries, ids, scores):
        rows.append({"query_id": q["query_id"], "item_ids": i, "scores": s})
    save(rows, f"{args.out}_{name}")

    with open(os.path.join(OUT_DIR, f"{args.cand}_{name}.json")) as f:
        cand = {}
        for r in json.load(f):
            cand[r["query_id"]] = r["item_ids"]
    rows = []
    for qi, q in enumerate(queries):
        c_ids = cand[q["query_id"]]
        c_rows = []
        for iid in c_ids:
            c_rows.append(row_of[iid])
        c_scores = (final_items[c_rows] @ q_vecs[qi]).tolist()
        pairs = sorted(zip(c_scores, c_ids), key=lambda x: x[0], reverse=True)
        s_list = []
        i_list = []
        for s, iid in pairs:
            s_list.append(s)
            i_list.append(iid)
        rows.append({"query_id": q["query_id"], "item_ids": i_list, "scores": s_list})
    save(rows, f"{args.out}_c_{name}")
