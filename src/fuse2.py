import argparse
import json
import os

from utils import OUT_DIR, data_path, load_json, recall_at_k

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="ds_lx")
ap.add_argument("--others", nargs="+", default=["dense_e5l", "dense_bb", "ce_l", "cer12e_l_max", "bm25"])
ap.add_argument("--base_w", type=float, default=5.0)
ap.add_argument("--other_w", type=float, default=1.0)
ap.add_argument("--other_ws", nargs="*", type=float, default=[], help="one weight per --others list (overrides --other_w)")
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--keep", type=int, default=100)
ap.add_argument("--keep_top", type=int, default=0, help="keep the base list's top K fixed, fill the rest from the fusion")
ap.add_argument("--out", default="f2")
ap.add_argument("--search", action="store_true")
args = ap.parse_args()

train = load_json(data_path("train_gold.json"))
gold_of = {}
for q in train:
    gold_of[q["query_id"]] = q["item_id"]


def load(tag, name):
    with open(os.path.join(OUT_DIR, f"{tag}_{name}.json")) as f:
        rows = {}
        for r in json.load(f):
            rows[r["query_id"]] = r["item_ids"]
    return rows


def weights_of():
    if args.other_ws:
        assert len(args.other_ws) == len(args.others), "one weight per --others list"
        return args.other_ws
    ws = []
    for _ in args.others:
        ws.append(args.other_w)
    return ws


def fuse(base, others, base_w, other_w, k):
    ws = weights_of() if other_w is None else None
    result = {}
    for qid in base:
        score = {}
        for rank, iid in enumerate(base[qid], start=1):
            score[iid] = score.get(iid, 0.0) + base_w / (k + rank)
        for j, o in enumerate(others):
            w = ws[j] if ws is not None else other_w
            for rank, iid in enumerate(o[qid], start=1):
                score[iid] = score.get(iid, 0.0) + w / (k + rank)
        ranked = sorted(score.items(), key=lambda x: x[1], reverse=True)[: args.keep]
        ids = []
        scs = []
        fixed = set()
        top_score = ranked[0][1] if ranked else 0.0
        for k_i, iid in enumerate(base[qid][: args.keep_top]):
            ids.append(iid)
            scs.append(top_score + 1.0 + (args.keep_top - k_i))
            fixed.add(iid)
        for iid, s in ranked:
            if iid in fixed:
                continue
            ids.append(iid)
            scs.append(s)
        result[qid] = (ids[: args.keep], scs[: args.keep])
    return result


def compare(base, new):
    gained = 0
    lost = 0
    for qid in base:
        g = gold_of[qid]
        b = g in base[qid][:10]
        n = g in new[qid][:10]
        if n and not b:
            gained += 1
        if b and not n:
            lost += 1
    return gained, lost


def report(base, new, label):
    qids = list(base.keys())
    gold = []
    ids_new = []
    for qid in qids:
        gold.append(gold_of[qid])
        ids_new.append(new[qid])
    gained, lost = compare(base, new)
    print(f"[dev] {label:<28s} R@1 {recall_at_k(ids_new, gold, 1):.4f}  R@10 {recall_at_k(ids_new, gold, 10):.4f}"
          f"  gained {gained:3d}  lost {lost:3d}  net {gained - lost:+4d}")


base_dev = load(args.base, "dev")
others_dev = []
for t in args.others:
    others_dev.append(load(t, "dev"))
report(base_dev, base_dev, f"{args.base} (no fusion)")

if args.search:
    for keep_top in (0, 3, 5, 7, 8, 9):
        args.keep_top = keep_top
        fused = fuse(base_dev, others_dev, args.base_w, args.other_w, args.k)
        new = {}
        for qid in fused:
            new[qid] = fused[qid][0]
        report(base_dev, new, f"keep_top {keep_top} (w {args.base_w}, k {args.k})")
    args.keep_top = 0
    for base_w in (2.0, 3.0, 5.0, 8.0):
        for k in (3, 10, 20, 60):
            fused = fuse(base_dev, others_dev, base_w, args.other_w, k)
            new = {}
            for qid in fused:
                new[qid] = fused[qid][0]
            report(base_dev, new, f"base_w {base_w:<4} k {k:<3d}")
    raise SystemExit

for name in ("dev", "test"):
    base = base_dev if name == "dev" else load(args.base, name)
    others = others_dev if name == "dev" else []
    if name == "test":
        for t in args.others:
            others.append(load(t, "test"))
    fused = fuse(base, others, args.base_w, None, args.k)
    if name == "dev":
        new = {}
        for qid in fused:
            new[qid] = fused[qid][0]
        report(base_dev, new, f"base_w {args.base_w} k {args.k}")
    rows = []
    for qid in base:
        ids, scs = fused[qid]
        rows.append({"query_id": qid, "item_ids": ids, "scores": scs})
    path = os.path.join(OUT_DIR, f"{args.out}_{name}.json")
    with open(path, "w") as f:
        json.dump(rows, f)
    print("saved", path)
