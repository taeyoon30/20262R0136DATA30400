import argparse
import json
import os
import time

import bm25s
import numpy
import Stemmer

from utils import OUT_DIR, data_path, item_text, load_json, query_text, recall_at_k, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=100, help="candidates kept per query")
ap.add_argument("--exclude_train", action="store_true")
ap.add_argument("--max_query_words", type=int, default=400)
ap.add_argument("--threads", type=int, default=os.cpu_count())
args = ap.parse_args()

set_seed(42)
catalog = load_json(data_path("catalog.json"))
train = load_json(data_path("train_gold.json"))
test = load_json(data_path("test_queries.json"))
with open(os.path.join(OUT_DIR, "split.json")) as f:
    split=json.load(f)

item_ids = []
corpus=[]
for item in catalog:
    item_ids.append(item['item_id'])
    corpus.append(item_text(item))
stemmer = Stemmer.Stemmer("english")

t0 = time.time()
corpus_tok = bm25s.tokenize(corpus, stopwords="en", stemmer=stemmer, show_progress=False)
retriever = bm25s.BM25()
retriever.index(corpus_tok, show_progress=False)
print(f"indexed {len(catalog)} items in {time.time() - t0:.1f}s")


def retrieve(queries, banned=None):
    texts = []
    for q in queries:
        w=query_text(q).split()
        texts.append(' '.join(w[:args.max_query_words]))
    q_tok = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False)
    extra = len(banned) if banned else 0
    k = min(args.k + extra, len(item_ids))
    docs, scores = retriever.retrieve(q_tok, k=k, n_threads=args.threads, show_progress=False)
    all_id=[]
    all_score=[]
    for d, s in zip(docs, scores):
        id=[]
        sc=[]
        for i, j in zip(d, s):
            iid=item_ids[i]
            if banned and iid in banned:
                continue
            id.append(iid)
            sc.append(float(j))
            if len(id)==args.k:
                break
        all_id.append(id)
        all_score.append(sc)
    return all_id, all_score


dev = []
for i in split['dev']:
    dev.append(train[i])
banned_dev = None
if args.exclude_train:
    banned_dev=set()
    for i in split['train']:
        banned_dev.add(train[i]['item_id'])
t0 = time.time()
dev_ids, dev_scores = retrieve(dev, banned_dev)
gold = []
for i in dev:
    gold.append(i['item_id'])

for k in (1, 10, 50, 100):
    if k <= args.k:
        print(f"[dev] Recall@{k}: {recall_at_k(dev_ids, gold, k):.4f}")

ban_test = None
if args.exclude_train:
    ban_test=set()
    for i in train:
        ban_test.add(i['item_id'])

t0 = time.time()
test_ids, test_scores = retrieve(test, ban_test)
print(f"[test] retrieved in {time.time() - t0:.1f}s")

def save(name, query, id, score):
    rows=[]
    for q, i, s in zip(query, id, score):
        rows.append({'query_id': q['query_id'], 'item_ids': i, 'scores': s})
    path=os.path.join(OUT_DIR, f'{tag}_{name}.json')
    with open(path, 'w') as f:
        json.dump(rows, f)
    print('saved', path)        

tag = "bm25_excl" if args.exclude_train else "bm25"
save('dev', dev, dev_ids, dev_scores)
save('test', test, test_ids, test_scores)
