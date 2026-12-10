# Text Mining Assignment, Duplicate detection with LSH

This project finds duplicate TV listings in four Web shops (Amazon, Newegg, Best Buy and TheNerds). It uses LSH so that only a small fraction of all product pairs has to be compared.

## Approach

1. **Representation.** Each product becomes a set of tokens from three sources:
   - `code:` character 3-grams of product-code-like tokens in the title, such as `UN46ES6580`. Separators are removed so that the codes only contain letters or numbers.
   - `kv:` canonical core attributes from the key-value pairs: brand, screen size, vertical resolution and refresh rate. Different keys with the same meaning are mapped to one attribute. When there is no brand key, the brand is looked up in the title.
   - `w:` normalised title words. Shop names and boilerplate are removed, and inch and hertz notations are unified.

   Only the title and the key-value pairs are used. The `modelID` field is **only** used to build the gold standard for evaluation.
2. **Min-hashing** Random hash functions `h(x) = (a·x + b) mod p` simulate row permutations.
3. **LSH banding** The signature is split into *b* bands of *r* rows. Products that are identical in at least one band become candidate pairs. Pairs from the same Web shop are skipped.
4. **Classifier** computes eight pair features (code 3-gram similarity, title word similarity and core attribute matches) and trains a logistic regression model that classifies the LSH candidate pairs as duplicates or non-duplicates.

The baseline is the MSMP representation, which uses only title model words (van Dam et al., 2016).

## Code structure

```
lsh_main.py     # bootstrap experiment for the LSH step: tables + plots
f1_main.py      # bootstrap experiment for the full proposed method, first LSH then a logistic regression
failure_analysis.py # failure analysis of the false negatives and false positives after the full method is applied
dupdetect/
  data.py                 # loading the JSON, gold-standard duplicate pairs
  representation.py       # cleaning + proposed representation + MSMP baseline
  lsh.py                  # min-hash signatures and LSH banding
  evaluation.py           # bootstrap split, PQ, PC, F1*, fraction of comparisons
  classifier.py           # logistic regression to classify if a candidate pair is a duplicate
results/                  # generated CSVs and plots
```

## Usage

```bash
pip install -r requirements.txt
python lsh_main.py
python f1_main.py
python failure_analysis.py
```
# Watch out, the path for the data file is hardcoded in the code, so make sure to adjust this to your own path

The script writes:

- `results/lsh_results.csv`, `f1_results.csv`: results averaged over bootstraps.
- `results/pair_completeness.png`, `pair_quality.png`, `f1_star.png`, `f1.png`: the measures plotted against the fraction of comparisons.
- `results/failure_pairs.csv`, `failure_summary.csv`: the results of the failure analysis
## Evaluation

Bootstrapping draws *N* products with replacement. The unique drawn products (about 63%) form the training set and the remaining products form the test set. All measures are computed on the test set and averaged over the bootstraps.

- **Pair quality** = duplicates found / comparisons made
- **Pair completeness** = duplicates found / total duplicates
- **F1\*** = harmonic mean of pair quality and pair completeness
- **Fraction of comparisons** = comparisons made / all possible pairs
