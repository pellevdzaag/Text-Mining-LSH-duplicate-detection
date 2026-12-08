# Implementation of minhashing and LSH banding
import numpy as np

p = 10007 # a prime number larger than the number of rows, we have thousands of rows, so we take the first prime above 10.000

def build_vocabulary(token_sets):
    vocabulary = {}
    for s in token_sets:
        for t in sorted(s):
            if t not in vocabulary:
                vocabulary[t] = len(vocabulary)
    return vocabulary


def signatures(token_sets, n_hashes, seed=0):
    # Function to create the signatures, we get a matrix of signatures of shape (n_hashes, n_products)
    # row permutations are simulated with random hash functions h(x) = (a*x + b) mod p

    rng = np.random.default_rng(seed)
    a = rng.integers(1, p, size=n_hashes, dtype=np.int64)
    b = rng.integers(0, p, size=n_hashes, dtype=np.int64)
    vocabulary = build_vocabulary(token_sets)
    signature = np.full((n_hashes, len(token_sets)), np.iinfo(np.int64).max, dtype=np.int64)
    for col, s in enumerate(token_sets):
        if not s:
            continue  # empty set: signature stays "infinite" and never collides by accident
        rows = np.fromiter((vocabulary[t] for t in sorted(s)), dtype=np.int64)
        hashed = (np.outer(a, rows) % p + b[:, None]) % p
        signature[:, col] = hashed.min(axis=1)
    return signature


def lsh_candidate_pairs(signatures, bands, rows):
    # Function that returns pairs of columns that are identical in at least one band
    # Uses the first bands*rows of the signature matrix, so any (b,r), b*r <=240 can be evaluated

    n_hashes, n_items = signatures.shape
    if bands * rows > n_hashes:
        raise ValueError(f"bands*rows ({bands}*{rows}) exceeds signature length {n_hashes}")
    candidates = set()
    for band in range(bands):
        block = signatures[band * rows:(band + 1) * rows, :]
        buckets = {}
        for col in range(n_items):
            if block[0, col] == np.iinfo(np.int64).max:
                continue
            buckets.setdefault(block[:, col].tobytes(), []).append(col)
        for members in buckets.values():
            if len(members) > 1:
                for x in range(len(members)):
                    for y in range(x + 1, len(members)):
                        candidates.add((members[x], members[y]))
    return candidates


def threshold(bands, rows):
    # Approximate Jaccard at wich the s-curve is steepest
    return (1.0 / bands) ** (1.0 / rows)
