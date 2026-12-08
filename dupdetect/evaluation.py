# Bootstrapping and LSH evaluation by pair quality, completeness and F1 score
import numpy as np

def bootstrap_split(n_products, rng):
    # Boostrapping function
    drawn = rng.integers(0, n_products, size=n_products)
    train = np.unique(drawn)
    test = np.setdiff1d(np.arange(n_products), train)
    return train, test

def lsh_scores(candidates, true_pairs, n_products):
    # Function to assess LSH, pair quality, completeness and F1 score
    n_comparisons = len(candidates)
    found = len(candidates & true_pairs)
    total_possible = n_products * (n_products - 1) / 2
    pq = found / n_comparisons if n_comparisons else 0.0
    pc = found / len(true_pairs) if true_pairs else 0.0
    f1_star = 2 * pq * pc / (pq + pc) if (pq + pc) else 0.0
    return {
        "comparisons": n_comparisons,
        "duplicates_found": found,
        "total_duplicates": len(true_pairs),
        "fraction_of_comparisons": n_comparisons / total_possible,
        "pair_quality": pq,
        "pair_completeness": pc,
        "f1_star": f1_star,
    }
