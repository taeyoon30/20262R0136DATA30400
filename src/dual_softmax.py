import argparse
import json
import math
import os
from collections import Counter

from utils import OUT_DIR, data_path, load_json, recall_at_k

ap = argparse.ArgumentParser()
ap.add_argument("--cand", default="lgbm_bb2")
ap.add_argument("--alpha", type=float, default=1.0, help="strength of the item-side term (0 = off)")
ap.add_argument("--tau", type=float, default=1.0, help="softmax temperature over competing queries")
ap.add_argument("--depth", type=int, default=100, help="how many candidates per query compete")
ap.add_argument("--out", default="ds")
ap.add_argument("--search", action="store_true", help="print dev recall for a grid, then exit")
ap.add_argument("--pool", action="store_true", help="correct dev and test together, then split")
args = ap.parse_args()

def load(name):
    with open(os.path.join(OUT_DIR, f"{args.cand}_{name}.json")) as f:
        return json.load(f)

def correct(rows, alpha=None, tau=None):
    alpha = args.alpha if alpha is None else alpha
    tau = args.tau if tau is None else tau

    max_s = {}
    for r in rows:
        for iid, s in zip(r["item_ids"][: args.depth], r["scores"][: args.depth]):
            if iid not in max_s or s > max_s[iid]:
                max_s[iid] = s
    sum_exp = {}
    for r in rows:
        for iid, s in zip(r["item_ids"][: args.depth], r["scores"][: args.depth]):
            sum_exp[iid] = sum_exp.get(iid, 0.0) + math.exp((s - max_s[iid]) / tau)
    lse = {}
    for iid in sum_exp:
        lse[iid] = max_s[iid] / tau + math.log(sum_exp[iid])

    new_rows = []
    for r in rows:
        pairs = []
        for k, (iid, s) in enumerate(zip(r["item_ids"], r["scores"])):
            if k < args.depth:
                log_p = s / tau - lse[iid]
                pairs.append((s + alpha * tau * log_p, iid))
            else:
                pairs.append((s, iid))
        pairs.sort(key=lambda x: x[0], reverse=True)
        ids = []
        scs = []
        for s, iid in pairs:
            ids.append(iid)
            scs.append(s)
        new_rows.append({"query_id": r["query_id"], "item_ids": ids, "scores": scs})
    return new_rows

def collisions(rows):
    top1 = Counter()
    for r in rows:
        top1[r["item_ids"][0]] += 1
    covered = 0
    for n in top1.values():
        if n > 1:
            covered += n
    return covered / len(rows) 

train = load_json(data_path("train_gold.json"))
gold_of = {}
for q in train:
    gold_of[q["query_id"]] = q["item_id"]
dev_rows = load("dev")
before, gold = [], []
for r in dev_rows:
    before.append(r["item_ids"])
    gold.append(gold_of[r["query_id"]])
if args.search:
    print(f"[dev] no correction:         R@1 {recall_at_k(before, gold, 1):.4f}  R@10 {recall_at_k(before, gold, 10):.4f}")
    for tau in (0.25, 0.5, 1.0, 2.0):
        for alpha in (0.25, 0.5, 1.0, 2.0):
            ids = []
            for r in correct(dev_rows, alpha, tau):
                ids.append(r["item_ids"])
            print(f"[dev] tau {tau:<4} alpha {alpha:<4}: R@1 {recall_at_k(ids, gold, 1):.4f}  R@10 {recall_at_k(ids, gold, 10):.4f}")
    raise SystemExit

test_rows = load("test")
if args.pool:
    both = correct(dev_rows + test_rows)
    new_dev = both[: len(dev_rows)]
    new_test = both[len(dev_rows):]
else:
    new_dev = correct(dev_rows)
    new_test = correct(test_rows)
after = []
for r in new_dev:
    after.append(r["item_ids"])
for k in (1, 10):
    print(f"[dev]  R@{k:<2d} {recall_at_k(before, gold, k):.4f} -> {recall_at_k(after, gold, k):.4f}")
print(f"[test] queries sharing their top-1 item: {collisions(test_rows):.1%} -> {collisions(new_test):.1%}")
changed = 0
for r0, r1 in zip(test_rows, new_test):
    if r0["item_ids"][0] != r1["item_ids"][0]:
        changed += 1
print(f"[test] top-1 changed for {changed} queries ({changed / len(test_rows):.1%})")
for name, rows in (("dev", new_dev), ("test", new_test)):
    path = os.path.join(OUT_DIR, f"{args.out}_{name}.json")
    with open(path, "w") as f:
        json.dump(rows, f)
    print("saved", path)
