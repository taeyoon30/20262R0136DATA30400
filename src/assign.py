import argparse
import json
import os

from utils import OUT_DIR, data_path, load_json, recall_at_k

ap = argparse.ArgumentParser()
ap.add_argument("--cand", default="ds", help="candidate list with comparable scores across queries")
ap.add_argument("--depth", type=int, default=20, help="candidates per query that take part in matching")
ap.add_argument("--margin", type=float, default=0.0)
ap.add_argument("--no_first", action="store_true", help="do not move the matched item to rank 1")
ap.add_argument("--out", default="asg")
ap.add_argument("--search", action="store_true")
args = ap.parse_args()

def load(name):
    with open(os.path.join(OUT_DIR, f"{args.cand}_{name}.json")) as f:
        return json.load(f)

def match(rows, depth):
    pairs = []
    for qi, r in enumerate(rows):
        for iid, s in zip(r["item_ids"][:depth], r["scores"][:depth]):
            pairs.append((s, qi, iid))
    pairs.sort(key=lambda x: x[0], reverse=True)
    item_owner = {}
    query_item = {}
    for s, qi, iid in pairs:
        if qi in query_item or iid in item_owner:
            continue
        item_owner[iid] = (qi, s)
        query_item[qi] = iid
    return item_owner, query_item

def rebuild(rows, margin, depth, first=True):
    item_owner, query_item = match(rows, depth)
    new_rows = []
    moved = 0
    for qi, r in enumerate(rows):
        mine = query_item.get(qi)
        head = []
        keep = []
        tail = []
        if first and mine is not None:
            head.append(mine)
        for iid, s in zip(r["item_ids"], r["scores"]):
            if first and iid == mine:
                continue
            owner = item_owner.get(iid)
            if owner is not None and owner[0] != qi and owner[1] - s > margin:
                tail.append(iid)
                moved += 1
            else:
                keep.append(iid)
        ids = head + keep + tail
        scores = []
        for k in range(len(ids)):
            scores.append(float(len(ids) - k))
        new_rows.append({"query_id": r["query_id"], "item_ids": ids, "scores": scores})
    return new_rows, moved

train = load_json(data_path("train_gold.json"))
gold_of = {}
for q in train:
    gold_of[q["query_id"]] = q["item_id"]

dev_rows = load("dev")
gold = []
before = []
for r in dev_rows:
    gold.append(gold_of[r["query_id"]])
    before.append(r["item_ids"])

def dev_report(rows, label):
    ids = []
    for r in rows:
        ids.append(r["item_ids"])
    print(f"[dev] {label:<28s} R@1 {recall_at_k(ids, gold, 1):.4f}  R@10 {recall_at_k(ids, gold, 10):.4f}")

print(f"[dev] {'no matching':<28s} R@1 {recall_at_k(before, gold, 1):.4f}  R@10 {recall_at_k(before, gold, 10):.4f}")
if args.search:
    for first in (True, False):
        for margin in (0.0, 0.25, 0.5, 1.0, 2.0):
            rows, _ = rebuild(dev_rows, margin, args.depth, first)
            dev_report(rows, f"first={first!s:<5} margin={margin}")
    raise SystemExit

new_dev, _ = rebuild(dev_rows, args.margin, args.depth, not args.no_first)
dev_report(new_dev, f"margin={args.margin}")
test_rows = load("test")
new_test, moved = rebuild(test_rows, args.margin, args.depth, not args.no_first)
changed = 0
for r0, r1 in zip(test_rows, new_test):
    if r0["item_ids"][0] != r1["item_ids"][0]:
        changed += 1
print(f"[test] top-1 changed for {changed} queries ({changed / len(test_rows):.1%}); "
      f"{moved} candidate slots demoted")
for name, rows in (("dev", new_dev), ("test", new_test)):
    path = os.path.join(OUT_DIR, f"{args.out}_{name}.json")
    with open(path, "w") as f:
        json.dump(rows, f)
    print("saved", path)
