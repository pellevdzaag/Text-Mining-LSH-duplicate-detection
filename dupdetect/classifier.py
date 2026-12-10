# Duplicate detection after LSH with a logistic regression classifier
# For every candidate pair from LSH we compute a small set of pair features,
# the classifier predicts the probability that the pair is a duplicate.
# Labels (from the modelID) are only used on the training set, the test set is only used for evaluation.

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dupdetect.representation import (build_brand_vocabulary, code_tokens, kv_tokens,
                                      product_codes, title_word_tokens)

feature_names = [
    "code_jaccard",      # jaccard of the code 3-grams
    "both_have_code",    # 1 if both titles contain a product code
    "code_exact_match",  # 1 if both titles share a complete product code
    "word_jaccard",      # jaccard of the normalised title words
    "brand",             # +1 same, -1 different, 0 unknown
    "size",
    "resolution",
    "refresh_rate",
]
kv_attributes = ["brand", "size", "res", "hz"]


def product_info(products):
    # Precompute everything per product once, so pair features are cheap
    brand_vocab = build_brand_vocabulary(products)
    info = []
    for p in products:
        kv = {}
        for tok in sorted(kv_tokens(p, brand_vocab)):        # e.g. "kv:size=46"
            attr, value = tok[3:].split("=", 1)
            kv[attr] = value
        info.append({
            "grams": code_tokens(p),
            "codes": product_codes(p.title),
            "words": title_word_tokens(p),
            "kv": kv,
        })
    return info


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _compare(kv_i, kv_j, attr):
    if attr not in kv_i or attr not in kv_j:
        return 0.0
    return 1.0 if kv_i[attr] == kv_j[attr] else -1.0


def pair_features(pairs, info):
    # Feature matrix with one row per pair (i, j), indices refer to the info list
    X = np.zeros((len(pairs), len(feature_names)))
    for row, (i, j) in enumerate(pairs):
        a, b = info[i], info[j]
        X[row, 0] = _jaccard(a["grams"], b["grams"])
        X[row, 1] = float(bool(a["codes"]) and bool(b["codes"]))
        X[row, 2] = float(bool(a["codes"] & b["codes"]))
        X[row, 3] = _jaccard(a["words"], b["words"])
        for k, attr in enumerate(kv_attributes):
            X[row, 4 + k] = _compare(a["kv"], b["kv"], attr)
    return X


def train_classifier(X, y, seed=0):
    # Features are standardised so the coefficients can be compared with each other
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    model.fit(X, y)
    return model


def one_match_per_shop(pairs, probs, threshold, shops):
    # A product has at most one duplicate in every other Web shop:
    # go through the pairs from most to least likely and skip a pair if one of the
    # products already has a match in the shop of the other product
    predicted = set()
    matched = set()   # (product, shop) combinations that already have a match
    for idx in np.argsort(-probs):
        if probs[idx] < threshold:
            break
        i, j = pairs[idx]
        if (i, shops[j]) in matched or (j, shops[i]) in matched:
            continue
        predicted.add((i, j))
        matched.add((i, shops[j]))
        matched.add((j, shops[i]))
    return predicted


def f1_scores(predicted, true_pairs):
    # Precision, recall and F1 on pair level
    tp = len(predicted & true_pairs)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(true_pairs) if true_pairs else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def best_threshold(pairs, probs, true_pairs, shops, grid=np.arange(0.05, 1.0, 0.05)):
    # Decision threshold that gives the highest F1 on the TRAINING set
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = f1_scores(one_match_per_shop(pairs, probs, t, shops), true_pairs)["f1"]
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t
