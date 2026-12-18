import argparse
import json
import math
import os
import re
import time

import lightgbm as lgb
import numpy
import torch
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import GroupKFold

from utils import (OUT_DIR, data_path, item_text, load_json, query_reviews, query_text,
                   recall_at_k, set_seed)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/dense_ft")
ap.add_argument("--cand", default="rrf", help="candidate list tag (outputs/<tag>_{dev,test}.json)")
ap.add_argument("--bm25", default="bm25", help="BM25 list tag used for bm25 features")
ap.add_argument("--out", default="lgbm")
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--n_estimators", type=int, default=300)
ap.add_argument("--learning_rate", type=float, default=0.05)
ap.add_argument("--num_leaves", type=int, default=31)
ap.add_argument("--extra", nargs="*", default=[], help="extra scored lists, e.g. ce -> features <tag>_score, <tag>_rank")
ap.add_argument("--hub", action="store_true", help="add competition (hubness) features")
ap.add_argument("--hub_src", default="cer12_bb_max", help="scored list used for hub_qrank/gap/logp")
ap.add_argument("--hub_depth", type=int, default=20, help="top-k of --cand used for hub_cnt")
ap.add_argument("--query_prefix", default="", help="prefix for reviews when --model is an E5 model")
ap.add_argument("--doc_prefix", default="", help="prefix for item texts when --model is an E5 model")
ap.add_argument("--rel", nargs="*", default=[], help="features also given relative to the query's best value")
ap.add_argument("--trunc", type=int, default=0, help="lambdarank_truncation_level (0 = LightGBM default)")
ap.add_argument("--lex2", action="store_true", help="candidate-local IDF overlap and number/color match features")
args = ap.parse_args()

set_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

FEATURES = ["rrf_score", "rrf_rank", "bm25_score", "bm25_rank",
            "cos_mean", "cos_max", "cos_min", "cos_std",
            "title_overlap", "title_hits", "store_in_reviews",
            "item_len", "has_desc", "has_features", "query_len"]
for tag in args.extra:
    FEATURES.append(f"{tag}_score")
    FEATURES.append(f'{tag}_rank')
if args.hub:
    FEATURES.extend(["hub_cnt", "hub_qrank", "hub_gap", "hub_logp"])
if args.lex2:
    FEATURES.extend(["lidf_sum", "lidf_cov", "lidf_max",
                     "num_match", "num_conflict", "color_match", "color_conflict"])
rel_cols = []
for f in args.rel:
    rel_cols.append(FEATURES.index(f))
for f in args.rel:
    FEATURES.append(f"rel_{f}")
    

catalog = load_json(data_path("catalog.json"))
train = load_json(data_path("train_gold.json"))
test = load_json(data_path("test_queries.json"))
with open(os.path.join(OUT_DIR, "split.json")) as f:
    split = json.load(f)

dev = []
for i in split["dev"]:
    dev.append(train[i])

def load_list(tag, name):
    with open(os.path.join(OUT_DIR, f"{tag}_{name}.json")) as f:
        rows = json.load(f)
    result = {}
    for r in rows:
        result[r["query_id"]] = (r["item_ids"], r["scores"])
    return result

hub_cnt = {}
hub_info = {}
if args.hub:
    for name in ("dev", "test"):
        for qid, (ids, _) in load_list(args.cand, name).items():
            for iid in ids[: args.hub_depth]:
                hub_cnt[iid] = hub_cnt.get(iid, 0) + 1
    per_item = {}
    for name in ("dev", "test"):
        for qid, (ids, scs) in load_list(args.hub_src, name).items():
            for iid, sc in zip(ids, scs):
                if iid not in per_item:
                    per_item[iid] = []
                per_item[iid].append((sc, qid))
    for iid, lst in per_item.items():
        lst.sort(key=lambda x: x[0], reverse=True)
        top = lst[0][0]
        total = 0.0
        for sc, _ in lst:
            total += math.exp(sc - top)
        lse = top + math.log(total)
        for pos, (sc, qid) in enumerate(lst):
            best_other = lst[1][0] if pos == 0 and len(lst) > 1 else (lst[0][0] if pos > 0 else None)
            gap = sc - best_other if best_other is not None else 10.0
            hub_info[(iid, qid)] = (math.log1p(pos), gap, sc - lse)
    print(f"hub stats: {len(hub_cnt)} items in pooled top-{args.hub_depth}, "
          f"{len(hub_info)} scored (item, query) pairs")


def hub_values(iid, qid):
    cnt = math.log1p(hub_cnt.get(iid, 0))
    if (iid, qid) in hub_info:
        qrank, gap, logp = hub_info[(iid, qid)]
    else:
        qrank, gap, logp = 5.0, -10.0, -20.0
    return [cnt, qrank, gap, logp]


STOP = {"the", "and", "for", "with", "from", "this", "that", "pack", "set", "inch",
        "inches", "size", "color", "black", "white", "new", "of", "to", "in", "a", "an"}
WORD = re.compile(r"[a-z0-9]+")

def words(text):
    result = set()
    for w in WORD.findall(text.lower()):
        if len(w) >= 3 and w not in STOP:
            result.add(w)
    return result

COLORS = {"black", "white", "red", "blue", "green", "yellow", "pink", "purple", "orange",
          "brown", "gray", "grey", "silver", "gold", "beige", "navy", "clear", "rose", "teal"} 

def all_tokens(text):
    result = set()
    for w in WORD.findall(text.lower()):
        result.add(w)
    return result

def num_tokens(tokens):
    result = set()
    for w in tokens:
        for ch in w:
            if ch.isdigit():
                result.add(w)
                break
    return result

row_of = {}
item_ids = []
item_texts = []
title_words = []
title_all = []
store_lower = []
item_len = []
has_desc = []
has_feat = []
for row, item in enumerate(catalog):
    row_of[item["item_id"]] = row
    item_ids.append(item["item_id"])
    text = item_text(item)
    item_texts.append(args.doc_prefix+text)
    title_words.append(words(item.get("title") or ""))
    title_all.append(all_tokens(item.get("title") or ""))
    store_lower.append((item.get("store") or "").lower().strip())
    item_len.append(math.log1p(len(text.split())))
    has_desc.append(1.0 if item.get("description") else 0.0)
    has_feat.append(1.0 if item.get("features") else 0.0)

model = SentenceTransformer(args.model, device=device)
if device == "cuda":
    model.half()

t0 = time.time()
model.max_seq_length = 256
item_emb = model.encode(item_texts, batch_size=args.batch, convert_to_tensor=True,
                        normalize_embeddings=True, show_progress_bar=True)
print(f"encoded items in {time.time() - t0:.1f}s")

def build(queries, name, with_labels):
    cand = load_list(args.cand, name)
    bm25 = load_list(args.bm25, name)
    extras=[]
    for t in args.extra:
        extras.append(load_list(t, name))
    reviews = []
    for q in queries:
        for r in query_reviews(q):
            reviews.append(args.query_prefix+r)
    model.max_seq_length = 128
    rev_emb = model.encode(reviews, batch_size=args.batch, convert_to_tensor=True,
                           normalize_embeddings=True, show_progress_bar=True)
    rev_emb = rev_emb.view(len(queries), 5, -1)
    q_mean = torch.nn.functional.normalize(rev_emb.float().mean(dim=1), dim=-1)

    X = []
    y = []
    groups = []
    keys = []
    for qi, q in enumerate(queries):
        qid = q["query_id"]
        cand_ids, cand_scores = cand[qid]
        bm_ids, bm_scores = bm25[qid]
        bm_pos = {}
        for rank, (iid, s) in enumerate(zip(bm_ids, bm_scores), start=1):
            bm_pos[iid] = (rank, s)

        extra_pos=[]
        for e in extras:
            id, sc=e[qid]
            pos={}
            for r, (iid, s) in enumerate(zip(id, sc), start=1):
                pos[iid]=(r, s)
            fall=(len(id)+1, (min(sc)-1.0) if (sc) else 0.0)
            extra_pos.append((pos, fall))

        text = query_text(q)
        q_words = words(text)
        q_lower = text.lower()
        q_len = math.log1p(len(text.split()))
        q_all = all_tokens(text)
        q_num = num_tokens(q_all)
        q_color = q_all & COLORS
        df = {}
        for iid in cand_ids:
            for w in title_words[row_of[iid]]:
                df[w] = df.get(w, 0) + 1
        n_cand = len(cand_ids)

        rows = []
        for iid in cand_ids:
            rows.append(row_of[iid])
        cand_emb = item_emb[rows].float()
        per_review = (rev_emb[qi].float() @ cand_emb.T)
        cos_mean = (q_mean[qi] @ cand_emb.T).tolist()
        cos_max = per_review.max(dim=0).values.tolist()
        cos_min = per_review.min(dim=0).values.tolist()
        cos_std = per_review.std(dim=0).tolist()

        for rank, (iid, s) in enumerate(zip(cand_ids, cand_scores), start=1):
            r = row_of[iid]
            j = rank - 1
            b_rank, b_score = bm_pos.get(iid, (101, 0.0))
            tw = title_words[r]
            hits = len(tw & q_words)
            store = store_lower[r]
            extra_value=[]
            for pos, fall in extra_pos:
                e_rank, e_score=pos.get(iid, fall)
                extra_value.append(e_score)
                extra_value.append(e_rank)
            lex_value = []
            if args.lex2:
                l_sum = 0.0
                l_max = 0.0
                for w in tw & q_words:
                    v = math.log((n_cand + 1) / (df[w] + 1))
                    l_sum += v
                    l_max = max(l_max, v)
                l_total = 0.0
                for w in tw:
                    l_total += math.log((n_cand + 1) / (df[w] + 1))
                t_num = num_tokens(title_all[r])
                t_color = title_all[r] & COLORS
                lex_value = [l_sum, l_sum / l_total if l_total > 0 else 0.0, l_max,
                             len(t_num & q_num),
                             1.0 if t_num and q_num and not (t_num & q_num) else 0.0,
                             len(t_color & q_color),
                             1.0 if t_color and q_color and not (t_color & q_color) else 0.0]
            X.append([s, rank, b_score, b_rank,
                      cos_mean[j], cos_max[j], cos_min[j], cos_std[j],
                      hits / len(tw) if tw else 0.0, hits,
                      1.0 if len(store) >= 3 and store in q_lower else 0.0,
                      item_len[r], has_desc[r], has_feat[r], q_len] + extra_value
                     + (hub_values(iid, qid) if args.hub else [])+ lex_value)
            keys.append((qid, iid))
            if with_labels:
                y.append(1 if iid == q["item_id"] else 0)
        groups.append(len(cand_ids))
    X = numpy.array(X, dtype=numpy.float32)
    if rel_cols:
        rel = []
        start = 0
        for g in groups:
            block = X[start:start + g][:, rel_cols]
            rel.append(block - block.max(axis=0, keepdims=True))
            start += g
        X = numpy.hstack([X, numpy.vstack(rel)])
    return X, numpy.array(y), groups, keys

def ranked_lists(keys, scores, groups):
    qids, lists, score_lists = [], [], []
    start = 0
    for g in groups:
        pairs = []
        for k in range(start, start + g):
            pairs.append((scores[k], keys[k][1]))
        pairs.sort(key=lambda x: x[0], reverse=True)
        ids, scs = [], []           
        for s, iid in pairs:
            ids.append(iid)
            scs.append(float(s))
        qids.append(keys[start][0])
        lists.append(ids)
        score_lists.append(scs)
        start += g
    return qids, lists, score_lists

def make_ranker():
    extra = {}
    if args.trunc > 0:
        extra["lambdarank_truncation_level"] = args.trunc
    return lgb.LGBMRanker(objective="lambdarank", n_estimators=args.n_estimators,
                          learning_rate=args.learning_rate, num_leaves=args.num_leaves,
                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, verbose=-1, **extra)

t0 = time.time()
X, y, groups, keys = build(dev, "dev", with_labels=True)
print(f"dev features: {X.shape} in {time.time() - t0:.1f}s")

gold = []
for q in dev:
    gold.append(q["item_id"])

starts = []
s = 0
for g in groups:
    starts.append(s)
    s += g

fold_models = []
oof = numpy.zeros(len(y))
qidx = numpy.arange(len(groups))
for fold, (tr_q, va_q) in enumerate(GroupKFold(n_splits=5).split(qidx, groups=qidx)):
    tr_rows, va_rows = [], []
    tr_groups = []
    for q in tr_q:
        tr_rows.extend(range(starts[q], starts[q] + groups[q]))
        tr_groups.append(groups[q])
    for q in va_q:
        va_rows.extend(range(starts[q], starts[q] + groups[q]))
    ranker = make_ranker()
    ranker.fit(X[tr_rows], y[tr_rows], group=tr_groups)
    fold_models.append(ranker)
    oof[va_rows] = ranker.predict(X[va_rows])
    print(f"  fold {fold} done")

_, before, _ = ranked_lists(keys, -X[:, FEATURES.index("rrf_rank")], groups)
_, after, _ = ranked_lists(keys, oof, groups)
for k in (1, 5, 10, 50, 100):
    print(f"[dev] R@{k:<3d} candidates {recall_at_k(before, gold, k):.4f}"
          f"  ->  reranked {recall_at_k(after, gold, k):.4f}")

ranker = make_ranker()
ranker.fit(X, y, group=groups)

print("\nfeature importance (gain):")
gains = ranker.booster_.feature_importance(importance_type="gain")
total = gains.sum()
order = numpy.argsort(-gains)
for i in order:
    print(f"  {FEATURES[i]:<17s} {gains[i] / total:6.1%}")

t0 = time.time()
Xt, _, groups_t, keys_t = build(test, "test", with_labels=False)
print(f"test features: {Xt.shape} in {time.time() - t0:.1f}s")
pred_t = numpy.zeros(len(keys_t))
for m in fold_models:
    pred_t += m.predict(Xt) / len(fold_models)
qids, lists, score_lists = ranked_lists(keys_t, pred_t, groups_t)


def save(name, qids, lists, score_lists):
    rows = []
    for qid, ids, scs in zip(qids, lists, score_lists):
        rows.append({"query_id": qid, "item_ids": ids, "scores": scs})
    path = os.path.join(OUT_DIR, f"{args.out}_{name}.json")
    with open(path, "w") as f:
        json.dump(rows, f)
    print("saved", path)


dev_qids, _, dev_scores = ranked_lists(keys, oof, groups)
save("dev", dev_qids, after, dev_scores)
save("test", qids, lists, score_lists)
