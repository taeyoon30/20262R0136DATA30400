
import json
import os

import numpy

from utils import OUT_DIR, data_path, load_json, set_seed

N_DEV = 2000

set_seed(42)
train = load_json(data_path("train_gold.json"))
index = numpy.random.permutation(len(train))
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "split.json"), "w") as f:
    json.dump({"dev": index[:N_DEV].tolist(), "train": index[N_DEV:].tolist()}, f)
print(f"dev {N_DEV} / train {len(train) - N_DEV} -> {OUT_DIR}/split.json")
