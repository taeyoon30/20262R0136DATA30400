import argparse
import json
import os
from collections import Counter

from utils import OUT_DIR, data_path, load_json, recall_at_k
ap = argparse.ArgumentParser()
ap.add_argument("--cand", default="lgbm_bb")
args = ap.parse_args()

train = load_json(data_path("train_gold.json"))
with open(os.path.join(OUT_DIR, "split.json")) as f:
    split = json.load(f)

with open(os.path.join(OUT_DIR, f"{args.cand}_test.json")) as f:
    test_rows = json.load(f)
top1 = Counter()
for r in test_rows:
    top1[r["item_ids"][0]] += 1
dup_items = 0
dup_queries = 0
for item, n in top1.items():
    if n > 1:
        dup_items += 1
        dup_queries += n
print("== 1) top-1 collisions on test ==")
print(f"  queries: {len(test_rows)}, distinct top-1 items: {len(top1)}")
print(f"  items chosen as top-1 by 2+ queries: {dup_items} (covering {dup_queries} queries,"
      f" {dup_queries / len(test_rows):.1%})")

c_of = {}
for i in split["train"]:
    c_of[train[i]["item_id"]] = train[i]["category_path"]

with open(os.path.join(OUT_DIR, f"{args.cand}_dev.json")) as f:
    dev_rows = {}
    for r in json.load(f):
        dev_rows[r["query_id"]] = r["item_ids"]

before = []
after = []
gold = []
wrong_top1 = 0
wrong_top1_known = 0
wrong_top1_other_cat = 0
for i in split["dev"]:
    q = train[i]
    ids = dev_rows[q["query_id"]]
    true_cat = q["category_path"]
    kept = []
    for iid in ids:
        if iid in c_of and c_of[iid] != true_cat:
            continue
        kept.append(iid)
    before.append(ids)
    after.append(kept)
    gold.append(q["item_id"])
    if ids[0] != q["item_id"]:
        wrong_top1 += 1
        if ids[0] in c_of:
            wrong_top1_known += 1
            if c_of[ids[0]] != true_cat:
                wrong_top1_other_cat += 1

print("\n== 2) category upper bound on dev (perfect category, known items only) ==")
for k in (1, 10):
    print(f"  R@{k:<2d} now {recall_at_k(before, gold, k):.4f}"
          f"  ->  with category filter {recall_at_k(after, gold, k):.4f}")
print(f"  wrong top-1: {wrong_top1}; with known category: {wrong_top1_known};"
      f" of those, different category: {wrong_top1_other_cat}"
      f" ({wrong_top1_other_cat / max(wrong_top1_known, 1):.1%})")
