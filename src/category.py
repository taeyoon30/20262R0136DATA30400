"""Category classification as auxiliary information for reranking.

Course links: text classification, multi-task learning, GNN over the label space
(Label GCN, P5b), "infusing user-interested aspects" into retrieval.

Model
  * Text features: frozen embeddings from the fine-tuned bi-encoder
      query = mean of its 5 review vectors, item = item-text vector
  * Label embeddings: a 2-layer GCN over the category taxonomy graph
      (687 nodes = every path prefix, edges = parent-child). Node input
      features are the embeddings of the node names. The 500 leaf nodes are
      the classes.
  * Two heads (multi-task): review->category and item->category, sharing the
      GCN label embeddings. logits = proj(text) . label_emb^T
  * Loss = CE(query head) + CE(item head) on train-split instances.

Leak guard (same trap as "is this a train item"): a train item's category
predicted by a model trained on that item would be almost always right, while
dev/test candidates mostly get honest predictions. So train-split items are
predicted with 5-fold cross-fitting (a model that never saw them); every other
item, and all dev/test queries, use the average of the 5 fold models.

Output (usable with rerank_lgbm.py --extra):
  outputs/<out>_leaf_{dev,test}.json   sum_c P(c|reviews) P(c|item), 500 leaves
  outputs/<out>_top_{dev,test}.json    the same over the 13 top-level groups
  (candidates are those of --cand, re-sorted by the match score)

Usage:
  python src/category.py --model models/dense_e5st --query_prefix "query: " \
         --doc_prefix "passage: " --cand rrf_st --out cat
"""
import argparse
import json
import os
import time

import numpy
import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import KFold

from utils import OUT_DIR, data_path, item_text, load_json, query_reviews, recall_at_k, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/dense_e5st")
ap.add_argument("--query_prefix", default="")
ap.add_argument("--doc_prefix", default="")
ap.add_argument("--cand", default="rrf_st")
ap.add_argument("--out", default="cat")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=256, help="encoding batch size")
args = ap.parse_args()

set_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

catalog = load_json(data_path("catalog.json"))
train = load_json(data_path("train_gold.json"))
test = load_json(data_path("test_queries.json"))
with open(os.path.join(OUT_DIR, "split.json")) as f:
    split = json.load(f)

# ---------------- taxonomy graph ----------------
leaves = []
with open(data_path("category_taxonomy.txt"), encoding="utf-8") as f:
    for line in f:
        if line.strip():
            leaves.append(" > ".join(p.strip() for p in line.split(">")))
node_id = {}
nodes = []
edges = []
for path in leaves:
    parts = path.split(" > ")
    for k in range(1, len(parts) + 1):
        name = " > ".join(parts[:k])
        if name not in node_id:
            node_id[name] = len(nodes)
            nodes.append(name)
            if k > 1:
                edges.append((node_id[" > ".join(parts[:k - 1])], node_id[name]))
leaf_node = []
leaf_of = {}
for c, path in enumerate(leaves):
    leaf_node.append(node_id[path])
    leaf_of[path] = c
tops = sorted({p.split(" > ")[0] for p in leaves})
top_matrix = torch.zeros(len(leaves), len(tops))  # leaf -> top-level group
for c, path in enumerate(leaves):
    top_matrix[c, tops.index(path.split(" > ")[0])] = 1.0
print(f"taxonomy: {len(leaves)} leaves, {len(nodes)} nodes, {len(tops)} top-level groups")

# normalized adjacency D^-1/2 (A + I) D^-1/2
A = torch.eye(len(nodes))
for a, b in edges:
    A[a, b] = 1.0
    A[b, a] = 1.0
deg = A.sum(dim=1)
A_hat = (A / deg.sqrt().unsqueeze(1) / deg.sqrt().unsqueeze(0)).to(device)

# ---------------- frozen text embeddings ----------------
encoder = SentenceTransformer(args.model, device=device)
if device == "cuda":
    encoder.half()


def encode(texts, max_len):
    encoder.max_seq_length = max_len
    return encoder.encode(texts, batch_size=args.batch, convert_to_tensor=True,
                          normalize_embeddings=True, show_progress_bar=True).float().clone()


def encode_queries(queries):
    reviews = []
    for q in queries:
        for r in query_reviews(q):
            reviews.append(args.query_prefix + r)
    emb = encode(reviews, 128).view(len(queries), 5, -1).mean(dim=1)
    return F.normalize(emb, dim=-1)


t0 = time.time()
item_ids = []
item_texts = []
for item in catalog:
    item_ids.append(item["item_id"])
    item_texts.append(args.doc_prefix + item_text(item))
row_of = {}
for r, iid in enumerate(item_ids):
    row_of[iid] = r
item_emb = encode(item_texts, 256)
node_texts = []
for name in nodes:
    node_texts.append(args.doc_prefix + name)
node_emb = encode(node_texts, 64)

train_rows = split["train"]
dev_rows = split["dev"]
dev = []
for i in dev_rows:
    dev.append(train[i])
train_queries = []
for i in train_rows:
    train_queries.append(train[i])
q_train = encode_queries(train_queries)
q_dev = encode_queries(dev)
q_test = encode_queries(test)
print(f"encoded everything in {time.time() - t0:.0f}s")
del encoder
if device == "cuda":
    torch.cuda.empty_cache()

y_train = []
it_train = []
for i in train_rows:
    y_train.append(leaf_of[train[i]["category_path"]])
    it_train.append(row_of[train[i]["item_id"]])
y_train = torch.tensor(y_train, device=device)
it_train = torch.tensor(it_train, device=device)


# ---------------- model ----------------
class LabelGCNClassifier(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gcn1 = nn.Linear(dim, hidden)
        self.gcn2 = nn.Linear(hidden, hidden)
        self.q_proj = nn.Linear(dim, hidden)
        self.i_proj = nn.Linear(dim, hidden)
        self.drop = nn.Dropout(0.2)

    def label_emb(self):
        h = F.relu(A_hat @ self.gcn1(node_emb))
        h = A_hat @ self.gcn2(self.drop(h))
        return h[leaf_node]                              # (500, hidden)

    def forward(self, x, head):
        proj = self.q_proj if head == "q" else self.i_proj
        return self.drop(proj(x)) @ self.label_emb().T   # (n, 500)


def train_model(idx):
    model = LabelGCNClassifier(item_emb.shape[1], args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(42)
    idx = torch.tensor(idx)
    for _ in range(args.epochs):
        model.train()
        perm = idx[torch.randperm(len(idx), generator=gen)]
        for s in range(0, len(perm), 512):
            b = perm[s:s + 512].to(device)
            loss = (F.cross_entropy(model(q_train[b], "q"), y_train[b])
                    + F.cross_entropy(model(item_emb[it_train[b]], "i"), y_train[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def probs(model, x, head):
    out = []
    for s in range(0, len(x), 4096):
        out.append(F.softmax(model(x[s:s + 4096], head), dim=-1))
    return torch.cat(out)


# ---------------- 5-fold cross-fitting ----------------
p_item = torch.zeros(len(item_ids), len(leaves), device=device)
p_item_avg = torch.zeros_like(p_item)
p_dev = torch.zeros(len(dev), len(leaves), device=device)
p_test = torch.zeros(len(test), len(leaves), device=device)
train_item_rows = set(it_train.tolist())
kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
for fold, (tr, va) in enumerate(kf.split(numpy.arange(len(train_rows)))):
    model = train_model(tr)
    va_t = torch.tensor(va, device=device)
    pq = probs(model, q_train[va_t], "q")
    pi = probs(model, item_emb[it_train[va_t]], "i")
    p_item[it_train[va_t]] = pi                        # honest prediction for held-out train items
    acc_q = (pq.argmax(1) == y_train[va_t]).float().mean().item()
    acc_i = (pi.argmax(1) == y_train[va_t]).float().mean().item()
    print(f"  fold {fold}: held-out leaf accuracy  reviews {acc_q:.3f}  items {acc_i:.3f}")
    p_item_avg += probs(model, item_emb, "i") / args.folds
    p_dev += probs(model, q_dev, "q") / args.folds
    p_test += probs(model, q_test, "q") / args.folds

other = []
for r in range(len(item_ids)):
    if r not in train_item_rows:
        other.append(r)
other = torch.tensor(other, device=device)
p_item[other] = p_item_avg[other]                      # non-train items: average of fold models

y_dev = []
for q in dev:
    y_dev.append(leaf_of[q["category_path"]])
y_dev = torch.tensor(y_dev, device=device)
dev_gold_rows = []
for q in dev:
    dev_gold_rows.append(row_of[q["item_id"]])
dev_gold_rows = torch.tensor(dev_gold_rows, device=device)
top_m = top_matrix.to(device)
print(f"[dev] review->category leaf acc {(p_dev.argmax(1) == y_dev).float().mean().item():.3f}"
      f"  top-level acc {((p_dev @ top_m).argmax(1) == (F.one_hot(y_dev, len(leaves)).float() @ top_m).argmax(1)).float().mean().item():.3f}")
print(f"[dev] gold item->category leaf acc {(p_item[dev_gold_rows].argmax(1) == y_dev).float().mean().item():.3f}")


# ---------------- match scores for candidates ----------------
def save_lists(queries, p_query, name):
    with open(os.path.join(OUT_DIR, f"{args.cand}_{name}.json")) as f:
        cand = {}
        for r in json.load(f):
            cand[r["query_id"]] = r["item_ids"]
    leaf_rows = []
    top_rows = []
    for qi, q in enumerate(queries):
        ids = cand[q["query_id"]]
        rows = []
        for iid in ids:
            rows.append(row_of[iid])
        pi = p_item[torch.tensor(rows, device=device)]
        leaf = (pi @ p_query[qi]).tolist()
        top = ((pi @ top_m) @ (p_query[qi] @ top_m)).tolist()
        for out_rows, scores in ((leaf_rows, leaf), (top_rows, top)):
            pairs = sorted(zip(scores, ids), key=lambda x: x[0], reverse=True)
            s_list = []
            i_list = []
            for s, iid in pairs:
                s_list.append(s)
                i_list.append(iid)
            out_rows.append({"query_id": q["query_id"], "item_ids": i_list, "scores": s_list})
    for kind, out_rows in (("leaf", leaf_rows), ("top", top_rows)):
        path = os.path.join(OUT_DIR, f"{args.out}_{kind}_{name}.json")
        with open(path, "w") as f:
            json.dump(out_rows, f)
        print("saved", path)
    return leaf_rows


dev_leaf = save_lists(dev, p_dev, "dev")
save_lists(test, p_test, "test")

# how often the gold item has the highest category match among the candidates
gold = []
ranked = []
for q, r in zip(dev, dev_leaf):
    gold.append(q["item_id"])
    ranked.append(r["item_ids"])
print(f"[dev] candidates sorted by category match alone: R@1 {recall_at_k(ranked, gold, 1):.4f}"
      f"  R@10 {recall_at_k(ranked, gold, 10):.4f} (category is a filter, not a ranker)")
