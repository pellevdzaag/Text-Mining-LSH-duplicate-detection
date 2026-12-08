# Loading the TV dataset and building the reference with the modelID field which is 
# not used anywhere else in the code, it's just used for evaluation.

import json
from dataclasses import dataclass, field
from itertools import combinations

@dataclass
class Product:
    idx: int                 # position in the full product list
    shop: str
    title: str
    features: dict = field(default_factory=dict)  # key-value pairs (featuresMap)

def load_products(path):
    # return (products, model_ids), model_ids[i] is the gold label of product[i]
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    products, model_ids = [], []
    for model_id, descriptions in raw.items():
        for d in descriptions:
            products.append(Product(len(products), d["shop"], d["title"], d.get("featuresMap", {})))
            model_ids.append(model_id)
    return products, model_ids

def gold_pairs(indices, model_ids):
    # all true duplicate pairs (i, j), i < j, among the products
    by_model = {}
    for i in indices:
        by_model.setdefault(model_ids[i], []).append(i)
    pairs = set()
    for group in by_model.values():
        for i, j in combinations(sorted(group), 2):
            pairs.add((i, j))
    return pairs