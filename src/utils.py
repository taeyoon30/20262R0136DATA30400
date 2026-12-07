"""Shared helpers: seeding, data loading, text builders, metrics."""
import json
import os
import random

import numpy

DATA_DIR = os.environ.get("DATA_DIR", "./data")
OUT_DIR = os.environ.get("OUT_DIR", "./outputs")


def set_seed(seed = 42):
    random.seed(seed)
    numpy.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def data_path(name):
    p=os.path.join(DATA_DIR, name)
    if not os.path.exists(p):

        raise FileNotFoundError(f"{name} not found in {DATA_DIR}")
    return p


def to_text(x):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        a=[]
        for vec in a:
            a.append(to_text(vec))
        return " ".join(a)
    
    return str(x)


def item_text(item, max=1500):
    a = []
    a.append(to_text(item.get('title')))
    a.append(to_text(item.get('store')))
    a.append(to_text(item.get('features')))
    a.append(to_text(item.get('description'))[:max])

    not_empty=[]
    for p in a:
       if (p):
           not_empty.append(p)
    return ' '.join(not_empty)            


def query_reviews(q):
    t=[]
    for m in q['reviews']:
        t.append(m['text'])
    return t

def query_text(q):
    return " ".join(query_reviews(q))


def recall_at_k(ranked_id, gold_id, k=10):
    hit = 0
    for i, j in zip(ranked_id, gold_id):
        if j in i[:k]:
            hit+=1
    return hit / len(gold_id)
