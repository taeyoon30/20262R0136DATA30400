
import argparse
import json
import os

import lightgbm as lgb
import numpy
from sklearn.model_selection import GroupKFold

from utils import OUT_DIR, data_path, load_json, recall_at_k, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="ds_lx")
ap.add_argument("--others", nargs="+", default=["dense_e5l", "dense_e5st", "dense_bb", "bm25", "rrf_l",
                                               "ce_l", "cer12_l_max", "cer12e_l_max", "lgbm_lx"])
ap.add_argument("--base_top", type=int, default=30)
ap.add_argument("--n_estimators", type=int, default=200)
ap.add_argument("--learning_rate", type=float, default=0.05)
ap.add_argument("--num_leaves", type=int, default=15)
ap.add_argument("--out", default="stk")
args = ap.parse_args()

set_seed(42)
FAMILY = {"bm25": "lexical", "dense_bb": "dense", "dense_e5st": "dense", "dense_e5l": "dense",
          "rrf_l": "dense", "mil": "dense", "ce_l": "ce", "cer12_l_max": "ce", "cer12e_l_max": "ce",
          "ceel_l": "ce", "lgbm_lx": "ltr"}
FAMILIES = ["lexical", "dense", "ce", "ltr"]

train = load_json(data_path("train_gold.json"))
test = load_json(data_path("test_queries.json"))
with open(os.path.join(OUT_DIR, "split.json")) as f:
    split = json.load(f)
dev = []
for i in split["dev"]:
    dev.append(train[i])

FEATURES = ["base_score", "base_rank"]
for t in args.others:
    FEATURES.append(f"{t}_score")
    FEATURES.append(f"{t}_rank")
FEATURES.extend(["vote1", "vote3", "vote10"])
for fam in FAMILIES:
    FEATURES.append(f"fam_{fam}_top10")
FEATURES.extend(["rank_minus_best", "rank_minus_median", "q_margin12", "q_gap1_10", "q_jaccard10"])


def load(tag, name):
    with open(os.path.join(OUT_DIR, f"{tag}_{name}.json")) as f:
        rows = {}
        for r in json.load(f):
            rows[r["query_id"]] = (r["item_ids"], r["scores"])
    return rows


def build(queries, name, with_labels):
    base = load(args.base, name)
    others = []
    for t in args.others:
        others.append(load(t, name))
    X = []
    y = []
    groups = []
    keys = []
    for q in queries:
        qid = q["query_id"]
        b_ids, b_scs = base[qid]
        b_pos = {}
        for r, (iid, s) in enumerate(zip(b_ids, b_scs), start=1):
            b_pos[iid] = (r, s)
        b_fall = (len(b_ids) + 1, min(b_scs) - 1.0)

        o_pos = []
        o_fall = []
        o_top10 = []
        for o in others:
            ids, scs = o[qid]
            pos = {}
            for r, (iid, s) in enumerate(zip(ids, scs), start=1):
                pos[iid] = (r, s)
            o_pos.append(pos)
            o_fall.append((len(ids) + 1, (min(scs) - 1.0) if scs else 0.0))
            o_top10.append(set(ids[:10]))

        margin12 = b_scs[0] - b_scs[1] if len(b_scs) > 1 else 0.0
        gap1_10 = b_scs[0] - b_scs[9] if len(b_scs) > 9 else 0.0
        base_top10 = set(b_ids[:10])
        jac = 0.0
        for s10 in o_top10:
            union = base_top10 | s10
            jac += len(base_top10 & s10) / len(union) if union else 0.0
        jac /= max(len(o_top10), 1)

        pool = []
        seen = set()
        for iid in b_ids[: args.base_top]:
            if iid not in seen:
                seen.add(iid)
                pool.append(iid)
        for s10 in o_top10:
            for iid in s10:
                if iid not in seen:
                    seen.add(iid)
                    pool.append(iid)

        for iid in pool:
            b_rank, b_score = b_pos.get(iid, b_fall)
            row = [b_score, b_rank]
            ranks = []
            fam_votes = {}
            for fam in FAMILIES:
                fam_votes[fam] = 0
            v1 = 1 if b_rank <= 1 else 0
            v3 = 1 if b_rank <= 3 else 0
            v10 = 1 if b_rank <= 10 else 0
            for t, pos, fall in zip(args.others, o_pos, o_fall):
                r, s = pos.get(iid, fall)
                row.append(s)
                row.append(r)
                ranks.append(r)
                if r <= 1:
                    v1 += 1
                if r <= 3:
                    v3 += 1
                if r <= 10:
                    v10 += 1
                    fam_votes[FAMILY.get(t, "dense")] += 1
            row.extend([v1, v3, v10])
            for fam in FAMILIES:
                row.append(fam_votes[fam])
            row.append(b_rank - min(ranks))
            row.append(b_rank - float(numpy.median(ranks)))
            row.extend([margin12, gap1_10, jac])
            X.append(row)
            keys.append((qid, iid))
            if with_labels:
                y.append(1 if iid == q["item_id"] else 0)
        groups.append(len(pool))
    return numpy.array(X, dtype=numpy.float32), numpy.array(y), groups, keys, base

def ranked(keys, scores, groups, base):
    result = {}
    score_of = {}
    start = 0
    for g in groups:
        pairs = []
        for k in range(start, start + g):
            pairs.append((scores[k], keys[k][1]))
        pairs.sort(key=lambda x: x[0], reverse=True)
        qid = keys[start][0]
        ids = []
        scs = []
        seen = set()
        for s, iid in pairs:
            ids.append(iid)
            scs.append(float(s))
            seen.add(iid)
        low = scs[-1] - 1.0 if scs else 0.0
        for iid in base[qid][0]:
            if iid not in seen:
                ids.append(iid)
                low -= 0.001
                scs.append(low)
        result[qid] = (ids, scs)
        start += g
    return result

def make_ranker():
    return lgb.LGBMRanker(objective="lambdarank", n_estimators=args.n_estimators,
                          learning_rate=args.learning_rate, num_leaves=args.num_leaves,
                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, verbose=-1)


X, y, groups, keys, base_dev = build(dev, "dev", True)
print(f"dev pool: {X.shape[0]} rows, {len(groups)} queries, {X.shape[1]} features"
      f", gold in pool for {int(y.sum())} queries")

starts = []
s = 0
for g in groups:
    starts.append(s)
    s += g
fold_models = []
oof = numpy.zeros(len(y))
qidx = numpy.arange(len(groups))
for fold, (tr_q, va_q) in enumerate(GroupKFold(n_splits=5).split(qidx, groups=qidx)):
    tr_rows, va_rows, tr_groups = [], [], []
    for q in tr_q:
        tr_rows.extend(range(starts[q], starts[q] + groups[q]))
        tr_groups.append(groups[q])
    for q in va_q:
        va_rows.extend(range(starts[q], starts[q] + groups[q]))
    m = make_ranker()
    m.fit(X[tr_rows], y[tr_rows], group=tr_groups)
    fold_models.append(m)
    oof[va_rows] = m.predict(X[va_rows])

new_dev = ranked(keys, oof, groups, base_dev)
gold = []
before = []
after = []
gained = 0
lost = 0
for q in dev:
    qid = q["query_id"]
    gold.append(q["item_id"])
    before.append(base_dev[qid][0])
    after.append(new_dev[qid][0])
    b = q["item_id"] in base_dev[qid][0][:10]
    n = q["item_id"] in new_dev[qid][0][:10]
    if n and not b:
        gained += 1
    if b and not n:
        lost += 1
for k in (1, 10):
    print(f"[dev] R@{k:<2d} {args.base} {recall_at_k(before, gold, k):.4f}  ->  stacked {recall_at_k(after, gold, k):.4f}")
print(f"[dev] gained {gained}  lost {lost}  net {gained - lost:+d}")

full = make_ranker()
full.fit(X, y, group=groups)
gains = full.booster_.feature_importance(importance_type="gain")
order = numpy.argsort(-gains)
print("\nfeature importance (gain, top 15):")
shown = 0
for i in order:
    print(f"  {FEATURES[i]:<22s} {gains[i] / gains.sum():6.1%}")
    shown += 1
    if shown >= 15:
        break

Xt, _, groups_t, keys_t, base_test = build(test, "test", False)
pred = numpy.zeros(len(keys_t))
for m in fold_models:
    pred += m.predict(Xt) / len(fold_models)
new_test = ranked(keys_t, pred, groups_t, base_test)
changed = 0
for qid in new_test:
    if new_test[qid][0][:10] != base_test[qid][0][:10]:
        changed += 1
print(f"[test] top-10 changed for {changed} queries")

for name, result in (("dev", new_dev), ("test", new_test)):
    rows = []
    for qid in result:
        ids, scs = result[qid]
        rows.append({"query_id": qid, "item_ids": ids, "scores": scs})
    path = os.path.join(OUT_DIR, f"{args.out}_{name}.json")
    with open(path, "w") as f:
        json.dump(rows, f)
    print("saved", path)
