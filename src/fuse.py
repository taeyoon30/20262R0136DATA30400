import argparse
import json
import os

from utils import OUT_DIR, data_path, load_json, recall_at_k

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", nargs='+', default=['bm25', 'dense_ft'], help="tags of outputs/<tag>_dev.json and outputs/<tag>_test.json")
ap.add_argument("--weights", nargs='+', type=float, default=None)
ap.add_argument("--rrf_k", type=int, default=60)
ap.add_argument('--k', type=int, default=100, help='candidates kept after fusion')
ap.add_argument('--out', default='rrf')
ap.add_argument("--search", action='store_true', help='only print dev recall for a grid of weights, then exit')
args = ap.parse_args()

wg=args.weights
if wg is None:
    wg = []
    for _ in args.inputs:
        wg.append(1.0)
assert len(wg) == len(args.inputs), 'one weight per input'

def load_lists(name):
    result ={}
    for t in args.inputs:
        with open(os.path.join(OUT_DIR, f"{t}_{name}.json")) as f:
            rows = json.load(f)
        query={}
        for r in rows:
            query[r['query_id']]=r['item_ids']
        result[t]=query
    return result

def fuse(lists, query_ids, ws):
    all_id = []
    all_score = []
    for id in query_ids:
        score = {}
        for t, w in zip(args.inputs, ws):
            for rank, iid in enumerate(lists[t][id], start=1):
                score[iid] = score.get(iid, 0.0) + w / (args.rrf_k + rank)
        ranked = sorted(score.items(), key=lambda x: x[1], reverse=True)[: args.k]
        ids = []
        scs = []
        for i, s in ranked:
            ids.append(i)
            scs.append(s)
        all_id.append(ids)
        all_score.append(scs)
    return all_id, all_score

train = load_json(data_path('train_gold.json'))
with open(os.path.join(OUT_DIR, 'split.json')) as f:
    split = json.load(f)
dev_qid = []
gold = []
for i in split["dev"]:
    dev_qid.append(train[i]['query_id'])
    gold.append(train[i]['item_id'])
dev_lists = load_lists('dev')

def report(ids, label):
    l = label
    for k in (1, 10, 50, 100):
        if k<=args.k:
            l+=f"  R@{k} {recall_at_k(ids, gold, k):.4f}"
    print(l)

for tag in args.inputs:
    s = []
    for q in dev_qid:
        s.append(dev_lists[tag][q])
    report(s, f'[dev] {tag:>12s} alone:')

if args.search:
    assert len(args.inputs) == 2, '--search supports exactly two inputs'
    for w2 in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        ids, _ = fuse(dev_lists, dev_qid, [1.0, w2])
        report(ids, f"[dev] weights 1 : {w2:<4}     :")
    raise SystemExit
dev_id, dev_score = fuse(dev_lists, dev_qid, wg)
report(dev_id, f'[dev] fused {wg}:')
test = load_json(data_path('test_queries.json'))
test_qids = []
for q in test:
    test_qids.append(q['query_id'])
test_ids, test_scores = fuse(load_lists('test'), test_qids, wg)

def save(name, qids, ids, scores):
    rows = []
    for qid, i, s in zip(qids, ids, scores):
        rows.append({'query_id': qid, 'item_ids': i, 'scores': s})
    path = os.path.join(OUT_DIR, f"{args.out}_{name}.json")
    with open(path, "w") as f:
        json.dump(rows, f)
    print('saved', path)

save('dev', dev_qid, dev_id, dev_score)
save('test', test_qids, test_ids, test_scores)
