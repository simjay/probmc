# MovieLens Dataset

MovieLens is a classic recommendation dataset containing movie ratings from users.

## Dataset Description

MovieLens datasets are available in multiple sizes:
- **100K**: ~100,000 ratings from ~1,000 users on ~1,700 movies
- **1M**: ~1 million ratings from ~6,000 users on ~4,000 movies
- **10M**: ~10 million ratings from ~72,000 users on ~10,000 movies
- **20M**: ~20 million ratings from ~138,000 users on ~27,000 movies

## Download Instructions

### Automatic Download (Recommended)

```bash
# Download all MovieLens sizes
probmc data download --dataset movielens

# Or via Makefile
make download-data
```

The automatic download will extract datasets to:
- `data/movielens/ml-latest-small/` (100K)
- `data/movielens/ml-1m/` (1M)
- `data/movielens/ml-10M100K/` (10M)
- `data/movielens/ml-20m/` (20M)

### Manual Download

1. Visit https://grouplens.org/datasets/movielens/
2. Download desired dataset(s):
   - MovieLens Latest Small (25M) - contains 100K subset
   - MovieLens 1M Dataset
   - MovieLens 10M Dataset
   - MovieLens 20M Dataset
3. Extract to `data/movielens/` maintaining directory structure

## Expected File Structure

After extraction, you should have:

```
data/movielens/
├── ml-latest-small/          # 100K dataset
│   ├── ratings.csv
│   ├── movies.csv
│   └── tags.csv
├── ml-1m/                    # 1M dataset
│   ├── ratings.dat
│   ├── movies.dat
│   └── users.dat
├── ml-10M100K/               # 10M dataset
│   ├── ratings.dat
│   ├── movies.dat
│   └── tags.dat
└── ml-20m/                   # 20M dataset
    ├── ratings.csv
    ├── movies.csv
    └── tags.csv
```

## Usage

Load MovieLens dataset in Python:

```python
from probmc.benchmarks.datasets import load_movielens

# Load 100K dataset (default)
X, M = load_movielens('100k')

# Load 1M dataset
X, M = load_movielens('1m', min_ratings=10)

# Load 20M dataset
X, M = load_movielens('20m', min_ratings=20)
```

## Use Cases

MovieLens datasets are used for:
- **MCAR challenge**: Random holdout evaluation
- **MAR-like challenge**: Popularity-based masking
- **Cold-start challenge**: Few-shot user/item evaluation
- **Uncertainty challenge**: Uncertainty quantification evaluation

## Citation

If you use MovieLens in your research, please cite:

```
F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
History and Context. ACM Transactions on Interactive Intelligent
Systems (TiiS) 5, 4, Article 19 (December 2015), 19 pages.
DOI=http://dx.doi.org/10.1145/2827872
```

## References

- Dataset homepage: https://grouplens.org/datasets/movielens/
- GroupLens Research: https://grouplens.org/
