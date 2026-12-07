from collections import Counter

import numpy

from utils import data_path, load_json, item_text, query_reviews

catalog = load_json(data_path("catalog.json"))
train = load_json(data_path("train_gold.json"))
test = load_json(data_path("test_queries.json"))

print("== Raw record examples ==")
print("catalog[0] keys:", list(catalog[0].keys()))
print("train[0] keys  :", list(train[0].keys()))
print("test[0] keys   :", list(test[0].keys()))
print("train[0] first review:", repr(query_reviews(train[0])[0])[:300])
print()

print("== Sizes ==")
print(f"catalog {len(catalog)} | train {len(train)} | test {len(test)}")

print("\n== Catalog empty-field rates ==")
for f in ("title", "store", "features", "description"):
    empty=0
    for item in catalog:
        if not item.get(f):
            empty+= 1
    print(f"  {f:12s} empty: {empty:6d} ({empty / len(catalog):.1%})")
length=[]
for item in catalog:
    length.append(len(item_text(item).split()))
length=numpy.array(length)
print(f"  item text words: mean {length.mean():.0f}, median {numpy.median(length):.0f}, p95 {numpy.percentile(length, 95):.0f}")

print("\n== Train gold item uniqueness (key for exclusion trick) ==")
c_id = set()
for i in catalog:
    c_id.add(i['item_id'])
g = []
for q in train:
    g.append(q['item_id'])
count=Counter(g)

i_cat=0
for o in g:
    if o in c_id:
        i_cat+=1

print(f"  unique gold items: {len(count)} / {len(g)}  (max repeats: {max(count.values())})")
print(f"  gold items present in catalog: {i_cat} / {len(g)}")
print(f"  catalog items not used as train gold: {len(c_id - set(g))}")

print("\n== Reviews ==")
n_rev = Counter()
for q in (train+test):
    n_rev[len(q['reviews'])]+=1
print("  reviews per instance:", dict(n_rev))
review_len=[]
for i in train[:5000]:
    for j in query_reviews(i):
        review_len.append(len(j.split()))
review_len = numpy.array(review_len)
print(f"  review words: mean {review_len.mean():.0f}, median {numpy.median(review_len):.0f}, p95 {numpy.percentile(review_len, 95):.0f}")

print("\n== Categories ==")
cats = Counter()
for i in train:
    cats[i['category_path']] += 1
print(f"  distinct category paths in train: {len(cats)}")
for k, v in cats.most_common(5):
    print(f"  {v:5d}  {k}")
