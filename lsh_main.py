# Evaluate the LSH pre-selection step over bootstraps. 
# For every bootstrap, every representation and every (bands, rows) setting we
# compute pair quality, pair completeness, F1* and the fraction of comparisons
# on the out-of-sample (test) products. Results are averaged over bootstraps,
# written to results/lsh_results.csv and plotted to results/*.png.

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dupdetect.data import load_products, gold_pairs
from dupdetect.evaluation import bootstrap_split, lsh_scores
from dupdetect.lsh import signatures, lsh_candidate_pairs, threshold
from dupdetect.representation import msmp_representation, proposed_representation

representations = {
    "Proposed (all three)": lambda ps: proposed_representation(ps, ("code", "kv", "w")),
    "Code + kv": lambda ps: proposed_representation(ps, ("code", "kv")),
    "Words only": lambda ps: proposed_representation(ps, ("w",)),
    "Baseline MSMP (title model words)": msmp_representation,
}


def band_settings(n_hashes, max_rows=20):
    return [(n_hashes // r, r) for r in range(1, max_rows + 1)]


def run(data_path, n_bootstraps, n_hashes, out_dir, skip_same_shop=True):
    seed = 2004
    products, model_ids = load_products(data_path)
    rng = np.random.default_rng(seed)
    settings = band_settings(n_hashes)
    records = []

    for boot in range(n_bootstraps):
        _, test = bootstrap_split(len(products), rng)
        test_products = [products[i] for i in test]
        local_to_global = {local: int(g) for local, g in enumerate(test)}
        true_pairs = {tuple(sorted(p)) for p in gold_pairs(test, model_ids)}
        shops = [p.shop for p in test_products]
        print(f"bootstrap {boot + 1}: {len(test)} test products, {len(true_pairs)} duplicate pairs")

        for name, make_repr in representations.items():
            signature = signatures(make_repr(test_products), n_hashes, seed=seed + boot)
            for bands, rows in settings:
                cands = lsh_candidate_pairs(signature, bands, rows)
                # products from the same Web shop are never duplicates
                cands = {tuple(sorted((local_to_global[i], local_to_global[j]))) for i, j in cands if not (skip_same_shop and shops[i] == shops[j])}
                scores = lsh_scores(cands, true_pairs, len(test))
                records.append({"bootstrap": boot, "representation": name, "bands": bands, "rows": rows, "threshold": threshold(bands, rows), **scores})

    df = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    avg = (df.groupby(["representation", "bands", "rows", "threshold"], as_index=False)
             .mean(numeric_only=True).drop(columns="bootstrap")
             .sort_values(["representation", "fraction_of_comparisons"]))
    avg.to_csv(out_dir / "lsh_results.csv", index=False)
    plot(avg, out_dir)
    return avg


def plot(avg, out_dir):
    metrics = [("pair_completeness", "Pair completeness"),
               ("pair_quality", "Pair quality"),
               ("f1_star", "F1*-measure")]
    for col, label in metrics:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, grp in avg.groupby("representation", sort=False):
            ax.plot(grp["fraction_of_comparisons"], grp[col], marker="o", ms=3, label=name)
        ax.set_xlabel("Fraction of comparisons")
        ax.set_ylabel(label)
        if col != "pair_completeness":
            ax.set_xlim(0, 0.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / f"{col}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    data_path = "C:/Users/pelle/Documents/Master/Text Mining and Recommender Systems/TVs-all-merged.json"
    bootstraps = 5
    hashes = 240
    out = Path("results")
    avg = run(data_path, bootstraps, hashes, out, skip_same_shop=True)
    cols = ["representation", "bands", "rows", "threshold", "fraction_of_comparisons",
            "pair_completeness", "pair_quality", "f1_star"]
    print(avg[cols].round(4).to_string(index=False))
