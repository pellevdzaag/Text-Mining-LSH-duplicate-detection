# Failure analysis of the complete method at one LSH setting (default r = 4, b = 60).
# Uses exactly the same bootstraps, seeds and classifier as f1_main.py, and looks at the errors on the test sets:
#   1. duplicates missed by LSH (never became a candidate pair)
#   2. duplicates that were candidates but rejected by the classifier (false negatives)
#   3. non-duplicates predicted as duplicates (false positives)
# Every error gets one cause, based on the representation of the two products.
# The modelID is only used here to know which pairs are real duplicates (evaluation).
# Output: a summary in the terminal, results/failure_summary.csv and results/failure_pairs.csv (all errors with titles).

from pathlib import Path
import numpy as np
import pandas as pd

from dupdetect.data import load_products
from dupdetect.evaluation import bootstrap_split
from dupdetect.representation import proposed_representation
from dupdetect.classifier import (product_info, pair_features, train_classifier,
                                  one_match_per_shop, best_threshold)
from f1_main import make_subset, candidates


def attribute_conflict(a, b):
    # Core attributes that both products have, but with a different value
    return [attr for attr in ("brand", "size", "res", "hz")
            if attr in a["kv"] and attr in b["kv"] and a["kv"][attr] != b["kv"][attr]]


def code_jaccard(a, b):
    if not a["grams"] or not b["grams"]:
        return 0.0
    return len(a["grams"] & b["grams"]) / len(a["grams"] | b["grams"])


def cause_missed(a, b, same_shop):
    # Why a duplicate pair did not become a candidate pair
    if same_shop:
        return "same webshop (skipped by design)"
    if not a["codes"] or not b["codes"]:
        return "no product code in one of the titles"
    if code_jaccard(a, b) < 0.5:
        return "product codes written too differently"
    return "similar codes, missed by chance (LSH)"


def cause_false_negative(a, b, prob, threshold):
    # Why a candidate duplicate pair was rejected by the classifier
    if prob >= threshold:
        return "removed by one-match-per-webshop rule"
    if attribute_conflict(a, b):
        return "conflicting core attribute (" + ", ".join(attribute_conflict(a, b)) + ")"
    if not a["codes"] or not b["codes"]:
        return "no product code in one of the titles"
    if code_jaccard(a, b) < 0.5:
        return "product codes written too differently"
    return "probability just below threshold"


def cause_false_positive(a, b):
    # Why a non-duplicate pair was predicted as a duplicate
    if a["codes"] & b["codes"]:
        return "share a complete product code"
    if code_jaccard(a, b) >= 0.5:
        return "very similar product codes (same series)"
    if not attribute_conflict(a, b):
        return "no product code, matching core attributes"
    return "other"


def run(data_path, n_bootstraps, n_hashes, bands, rows, out_dir, skip_same_shop=True):
    seed = 2004                                   # same seed as f1_main.py, so the same bootstraps
    products, model_ids = load_products(data_path)
    rng = np.random.default_rng(seed)
    make_repr = lambda ps: proposed_representation(ps, ("code", "kv", "w"))
    errors = []

    for boot in range(n_bootstraps):
        train_idx, test_idx = bootstrap_split(len(products), rng)
        train_products, train_true, train_shops = make_subset(train_idx, products, model_ids)
        test_products, test_true, test_shops = make_subset(test_idx, products, model_ids)
        train_info, test_info = product_info(train_products), product_info(test_products)

        # train exactly as in f1_main.py
        train_pairs = candidates(train_products, train_shops, make_repr, n_hashes, bands, rows, seed + boot, skip_same_shop)
        y = np.array([pair in train_true for pair in train_pairs], dtype=int)
        model = train_classifier(pair_features(train_pairs, train_info), y, seed=seed)
        t = best_threshold(train_pairs, model.predict_proba(pair_features(train_pairs, train_info))[:, 1],
                           train_true, train_shops)

        # test
        test_pairs = candidates(test_products, test_shops, make_repr, n_hashes, bands, rows, seed + boot, skip_same_shop)
        probs = model.predict_proba(pair_features(test_pairs, test_info))[:, 1]
        prob_of = dict(zip(test_pairs, probs))
        predicted = one_match_per_shop(test_pairs, probs, t, test_shops)

        def record(kind, i, j, cause, prob=np.nan):
            errors.append({"bootstrap": boot, "error": kind, "cause": cause, "probability": prob,
                           "shop_1": test_shops[i], "title_1": test_products[i].title,
                           "shop_2": test_shops[j], "title_2": test_products[j].title,
                           "model_id_1": model_ids[test_products[i].idx], "model_id_2": model_ids[test_products[j].idx]})

        for i, j in sorted(test_true):
            a, b = test_info[i], test_info[j]
            if (i, j) not in prob_of:
                record("missed by LSH", i, j, cause_missed(a, b, test_shops[i] == test_shops[j]))
            elif (i, j) not in predicted:
                record("false negative (classifier)", i, j, cause_false_negative(a, b, prob_of[(i, j)], t), prob_of[(i, j)])
        for i, j in sorted(predicted - test_true):
            record("false positive (classifier)", i, j, cause_false_positive(test_info[i], test_info[j]), prob_of[(i, j)])

        tp = len(predicted & test_true)
        print(f"bootstrap {boot + 1}: {len(test_true)} duplicates, {len(test_pairs)} candidates, "
              f"{tp} found, {len(predicted) - tp} false positives")

    df = pd.DataFrame(errors)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "failure_pairs.csv", index=False)

    # average number per test set, and share within each error type
    summary = (df.groupby(["error", "cause"]).size().div(n_bootstraps).rename("per_test_set").reset_index())
    summary["share_of_error_type"] = summary["per_test_set"] / summary.groupby("error")["per_test_set"].transform("sum")
    summary = summary.sort_values(["error", "per_test_set"], ascending=[True, False])
    summary.to_csv(out_dir / "failure_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    data_path = "C:/Users/pelle/Documents/Master/Text Mining and Recommender Systems/TVs-all-merged.json"
    bootstraps = 5
    hashes = 240
    rows = 4
    bands = hashes // rows      # b = 60
    out = Path(__file__).resolve().parent / "results"
    summary = run(data_path, bootstraps, hashes, bands, rows, out, skip_same_shop=True)
    print(summary.round(3).to_string(index=False))
