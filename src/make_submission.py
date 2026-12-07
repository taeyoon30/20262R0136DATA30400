import csv
import json
import sys

from utils import data_path, load_json


src, dst = sys.argv[1], sys.argv[2]
with open(src) as f:
    rows=json.load(f)
pre={}
for r in rows:
    pre[r['query_id']]=r['item_ids']    
topk=10

test=load_json(data_path('test_queries.json'))
c_id=set()

for item in load_json(data_path('catalog.json')):
    c_id.add(item['item_id'])

field=['query_id']
for k in range(1, topk+1):
    field.append(f"item_id_{k}")

with open(dst, "w", newline="", encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(field)
    for a in test:
        top=[]
        for id in pre[a['query_id']]:
            if id not in top:
                top.append(id)
            if len(top)==topk:
                break

        assert len(top)==topk, f'{a["query_id"]} has only {len(top)} ids'
        for id in top:
            assert id in c_id, f'unknown item id {id}'
        w.writerow([a['query_id']]+top)            
print(f"wrote {len(test)} rows -> {dst}")
