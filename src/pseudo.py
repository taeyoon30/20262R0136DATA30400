import argparse
import json
import os

from utils import OUT_DIR, data_path, load_json

ap = argparse.ArgumentParser()
ap.add_argument("--cand", default="ds_all")
ap.add_argument("--frac", type=float, default=0.4, help="share of queries to pseudo-label")
ap.add_argument("--out", default="pseudo")
ap.add_argument("--search", action="store_true")
args = ap.parse_args()

train = load_json(data_path("train_gold.json"))
gold_of = {}
for q in train:
    gold_of[q["query_id"]] = q["item_id"]

def load(name):
    with open(os.path.join(OUT_DIR, f"{args.cand}_{name}.json")) as f:
        return json.load(f)

def select(rows, frac):
    scored = []
    for r in rows:
        s = r["scores"]
        margin = s[0] - s[1] if len(s) > 1 else s[0]
        scored.append((margin, r["query_id"], r["item_ids"][0]))
    scored.sort(key=lambda x: x[0], reverse=True)
    n_keep = int(len(scored) * frac)
    used = set()
    chosen = []
    for margin, qid, iid in scored:
        if len(chosen) >= n_keep:
            break
        if iid in used:
            continue
        used.add(iid)
        chosen.append({"query_id": qid, "item_id": iid, "margin": margin})
    return chosen

def precision(chosen):
    hit = 0
    for c in chosen:
        if gold_of.get(c["query_id"]) == c["item_id"]:
            hit += 1
    return hit / max(len(chosen), 1)

dev_rows = load("dev")
test_rows = load("test")
if args.search:
    print("frac | dev pseudo-labels | dev precision")
    for frac in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        chosen = select(dev_rows, frac)
        print(f"{frac:4.1f} | {len(chosen):17d} | {precision(chosen):.3f}")
    raise SystemExit

dev_chosen = select(dev_rows, args.frac)
test_chosen = select(test_rows, args.frac)
print(f"dev : {len(dev_chosen)} pseudo-labels, precision {precision(dev_chosen):.3f} (labels used only for this report)")
print(f"test: {len(test_chosen)} pseudo-labels")
for c in dev_chosen:
    c["split"] = "dev"
for c in test_chosen:
    c["split"] = "test"
path = os.path.join(OUT_DIR, f"{args.out}.json")
with open(path, "w") as f:
    json.dump(dev_chosen + test_chosen, f)
print("saved", path)
