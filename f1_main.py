# Evaluate the full method (LSH + logistic regression) over bootstraps.
# For every bootstrap, LSH representation and (bands, rows) setting:
#   1. train: LSH on the training products, pair features on the candidate pairs,
#      fit the logistic regression and choose the decision threshold (labels from modelID)
#   2. test: LSH on the test products with the same setting, predict the candidate pairs,
#      compute precision, recall and F1 (modelID only used for evaluation)
# As a reference the classifier is also run on all pairs (fraction of comparisons = 1).
# Results are averaged over bootstraps, written to results/f1_results.csv and plotted to results/f1.png.

from itertools import combinations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dupdetect.data import load_products, gold_pairs
from dupdetect.evaluation import bootstrap_split, lsh_scores
from dupdetect.lsh import signatures, lsh_candidate_pairs
from dupdetect.representation import msmp_representation, proposed_representation
from dupdetect.classifier import (feature_names, product_info, pair_features, train_classifier,
                                  one_match_per_shop, f1_scores, best_threshold)

representations = {
    "Proposed (all three)": lambda ps: proposed_representation(ps, ("code", "kv", "w")),
    "Baseline": msmp_representation,
}


def band_settings(n_hashes, max_rows=20):
    return [(n_hashes // r, r) for r in range(1, max_rows + 1)]


def make_subset(indices, products, model_ids):
    # Products of one split with local indices 0..n-1, plus the true pairs in local indices
    subset = [products[i] for i in indices]
    to_local = {int(g): local for local, g in enumerate(indices)}
    true_pairs = {(to_local[i], to_local[j]) for i, j in gold_pairs(indices, model_ids)}
    shops = [p.shop for p in subset]
    return subset, true_pairs, shops


def candidates(subset, shops, make_repr, n_hashes, bands, rows, seed, skip_same_shop):
    signature = signatures(make_repr(subset), n_hashes, seed=seed)
    cands = lsh_candidate_pairs(signature, bands, rows)
    return sorted((i, j) for i, j in cands if not (skip_same_shop and shops[i] == shops[j]))


def all_pairs(shops, skip_same_shop):
    return [(i, j) for i, j in combinations(range(len(shops)), 2)
            if not (skip_same_shop and shops[i] == shops[j])]


def fit_and_evaluate(train_pairs, train, test_pairs, test, seed):
    # train = (info, true_pairs, shops), test = (info, true_pairs, shops)
    train_info, train_true, train_shops = train
    test_info, test_true, test_shops = test
    y = np.array([pair in train_true for pair in train_pairs], dtype=int)
    if len(train_pairs) == 0 or y.min() == y.max():
        # not both classes among the training candidates: no model can be trained
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "decision_threshold": np.nan}, None

    model = train_classifier(pair_features(train_pairs, train_info), y, seed=seed)
    train_probs = model.predict_proba(pair_features(train_pairs, train_info))[:, 1]
    t = best_threshold(train_pairs, train_probs, train_true, train_shops)

    if len(test_pairs) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "decision_threshold": t}, model
    test_probs = model.predict_proba(pair_features(test_pairs, test_info))[:, 1]
    predicted = one_match_per_shop(test_pairs, test_probs, t, test_shops)
    return {**f1_scores(predicted, test_true), "decision_threshold": t}, model


def run(data_path, n_bootstraps, n_hashes, out_dir, skip_same_shop=True):
    seed = 2004
    products, model_ids = load_products(data_path)
    rng = np.random.default_rng(seed)
    settings = band_settings(n_hashes)
    records, coefficients = [], []

    for boot in range(n_bootstraps):
        train_idx, test_idx = bootstrap_split(len(products), rng)
        train_products, train_true, train_shops = make_subset(train_idx, products, model_ids)
        test_products, test_true, test_shops = make_subset(test_idx, products, model_ids)
        train = (product_info(train_products), train_true, train_shops)
        test = (product_info(test_products), test_true, test_shops)
        print(f"bootstrap {boot + 1}: {len(train_idx)} train / {len(test_idx)} test products")

        # reference: classifier on all pairs, no LSH
        scores, model = fit_and_evaluate(all_pairs(train_shops, skip_same_shop), train,
                                         all_pairs(test_shops, skip_same_shop), test, seed)
        records.append({"bootstrap": boot, "representation": "All comparisons (no LSH)",
                        "bands": 0, "rows": 0, "fraction_of_comparisons": 1.0, **scores})

        for name, make_repr in representations.items():
            for bands, rows in settings:
                train_pairs = candidates(train_products, train_shops, make_repr, n_hashes,
                                         bands, rows, seed + boot, skip_same_shop)
                test_pairs = candidates(test_products, test_shops, make_repr, n_hashes,
                                        bands, rows, seed + boot, skip_same_shop)
                scores, model = fit_and_evaluate(train_pairs, train, test_pairs, test, seed)
                lsh = lsh_scores(set(test_pairs), test_true, len(test_products))
                records.append({"bootstrap": boot, "representation": name, "bands": bands, "rows": rows,
                                "fraction_of_comparisons": lsh["fraction_of_comparisons"],
                                "pair_completeness": lsh["pair_completeness"],
                                "pair_quality": lsh["pair_quality"], **scores})
                if model is not None:
                    coefs = model[-1].coef_[0]
                    coefficients.append({"bootstrap": boot, "representation": name, "bands": bands,
                                         "rows": rows, **dict(zip(feature_names, coefs))})

    df = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    avg = (df.groupby(["representation", "bands", "rows"], as_index=False)
             .mean(numeric_only=True).drop(columns="bootstrap")
             .sort_values(["representation", "fraction_of_comparisons"]))
    avg.to_csv(out_dir / "f1_results.csv", index=False)
    plot(avg, out_dir)
    return avg


def plot(avg, out_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    reference = avg[avg["representation"] == "All comparisons (no LSH)"]["f1"].iloc[0]
    for name, grp in avg[avg["representation"] != "All comparisons (no LSH)"].groupby("representation", sort=False):
        ax.plot(grp["fraction_of_comparisons"], grp["f1"], marker="o", ms=3, label=name)
    ax.axhline(reference, color="grey", linestyle="--", label="All comparisons (no LSH)")
    ax.set_xlabel("Fraction of comparisons")
    ax.set_ylabel("F1-measure")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "f1.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    data_path = "C:/Users/pelle/Documents/Master/Text Mining and Recommender Systems/TVs-all-merged.json"
    bootstraps = 5
    hashes = 240
    out = Path("results")
    avg = run(data_path, bootstraps, hashes, out, skip_same_shop=True)
    cols = ["representation", "bands", "rows", "fraction_of_comparisons", "pair_completeness",
            "precision", "recall", "f1", "decision_threshold"]
    print(avg[cols].round(4).to_string(index=False))
