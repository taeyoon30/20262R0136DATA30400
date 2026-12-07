import argparse
import json
import os
import time

import bm25s
import Stemmer
import torch
from sentence_transformers import SentenceTransformer

from utils import OUT_DIR, data_path, load_json, query_reviews, query_text, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--model", default='models/dense_ft')
ap.add_argument("--k", type=int, default=100)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--review_max_len", type=int, default=128)
ap.add_argument("--max_query_words", type=int, default=400)
args = ap.parse_args()

set_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

train = load_json(data_path('train_gold.json'))
test = load_json(data_path('test_queries.json'))
with open(os.path.join(OUT_DIR, 'split.json')) as f:
    split = json.load(f)

m = SentenceTransformer(args.model, device=device)
m.max_seq_length = args.review_max_len
if device == 'cuda':
    m.half()
stemmer = Stemmer.Stemmer('english')

def encode_instances(instances):
    reviews = []
    for q in instances:
        for r in query_reviews(q):
            reviews.append(r)
    emb = m.encode(reviews, batch_size=args.batch, convert_to_tensor=True,
                       normalize_embeddings=True, show_progress_bar=True)
    emb = emb.view(len(instances), 5, -1).mean(dim=1)
    return torch.nn.functional.normalize(emb, dim=-1)

def short_text(q):
    words = query_text(q).split()
    return ' '.join(words[: args.max_query_words])

def run(queries, p_rows):
    p_items = []
    p_instances = []
    for i in p_rows:
        p_items.append(train[i]['item_id'])
        p_instances.append(train[i])

    t0 = time.time()
    p_emb = encode_instances(p_instances)
    q_emb = encode_instances(queries)
    dense_ids = []
    dense_scores = []
    for start in range(0, len(queries), 1024):
        scores = (q_emb[start:start + 1024] @ p_emb.T).float()
        top_s, top_i = scores.topk(args.k, dim=1)
        for s_row, i_row in zip(top_s.tolist(), top_i.tolist()):
            ids = []
            for i in i_row:
                ids.append(p_items[i])
            dense_ids.append(ids)
            dense_scores.append(s_row)
    print(f"  dense profiles done in {time.time() - t0:.1f}s")

    t0 = time.time()
    docs = []
    for q in p_instances:
        docs.append(query_text(q))
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(docs, stopwords='en', stemmer=stemmer, show_progress=False),
                    show_progress=False)
    texts = []
    for q in queries:
        texts.append(short_text(q))
    q_tok = bm25s.tokenize(texts, stopwords='en', stemmer=stemmer, show_progress=False)
    res, res_scores = retriever.retrieve(q_tok, k=args.k, n_threads=os.cpu_count(),
                                         show_progress=False)
    bm25_ids = []
    bm25_scores = []
    for d_row, s_row in zip(res, res_scores):
        ids = []
        scs = []
        for d, s in zip(d_row, s_row):
            ids.append(p_items[d])
            scs.append(float(s))
        bm25_ids.append(ids)
        bm25_scores.append(scs)
    print(f'  bm25 profiles done in {time.time() - t0:.1f}s')
    return (dense_ids, dense_scores), (bm25_ids, bm25_scores)

def save(tag, name, query, ids, scores):
    rows = []
    for q, i, s in zip(query, ids, scores):
        rows.append({'query_id': q['query_id'], 'item_ids': i, 'scores': s})
    path = os.path.join(OUT_DIR, f'{tag}_{name}.json')
    with open(path, 'w') as f:
        json.dump(rows, f)
    print('saved', path)

dev = []
for i in split['dev']:
    dev.append(train[i])
print(f"[dev] {len(dev)} queries, {len(split['train'])} profiles")
(d_ids, d_sc), (b_ids, b_sc) = run(dev, split["train"])
save("dense_prof", "dev", dev, d_ids, d_sc)
save("bm25_prof", "dev", dev, b_ids, b_sc)
all_rows = list(range(len(train)))
print(f"[test] {len(test)} queries, {len(all_rows)} profiles")
(d_ids, d_sc), (b_ids, b_sc) = run(test, all_rows)
save('dense_prof', "test", test, d_ids, d_sc)
save('bm25_prof', "test", test, b_ids, b_sc)
