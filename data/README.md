# Dataset Installation Guide

This directory contains all datasets used for benchmarking ProbMC. Each dataset has its own subdirectory with specific installation instructions.

## Quick Start

Download all datasets at once:

```bash
make download-data
```

Or use the CLI:

```bash
probmc data download --all
```

## Available Datasets

| Dataset | Size | Download Method | Used For | Directory |
|---------|------|----------------|----------|-----------|
| MovieLens | 100K / 1M / 10M / 20M | Automatic | MCAR evaluation | `movielens/` |
| Coat | ~290 users × 300 items | Manual | Real MNAR evaluation | `coat/` |
| Yahoo! R3 | ~15K users × 1K items | Manual | Real MNAR evaluation (randomized test) | `yahoo_r3/` |
| Synthetic | Configurable | Generated | MCAR/MAR/MNAR evaluation | Generated on-the-fly |

## Installation by Dataset

### MovieLens
- **Automatic**: `probmc data download --dataset movielens`
- See [movielens/README.md](movielens/README.md) for details

### Coat
- **Manual download**: Download from [Cornell MNAR page](https://www.cs.cornell.edu/~schnabts/mnar/)
- **Purpose**: Explicit ratings with selection bias (real MNAR)
- **Structure**: 
  - `train.ascii`: Ratings for self-selected items (biased training set)
  - `test.ascii`: Ratings for random items (unbiased test set)
  - `propensities.ascii`: Learned propensities for IPS weighting
- **Usage**: `from probmc.benchmarks.datasets import load_coat; X_train, M_train, X_test, M_test = load_coat()`
- See `probmc/datasets/coat.py` for details

### Yahoo! R3
- **Manual download**: Download from [Kaggle](https://www.kaggle.com/datasets/limitiao/yahoor3)
- **Purpose**: Ratings with randomized exposure test set (gold-standard for MNAR evaluation)
- **Structure**:
  - `user.txt`: Training set (self-selected items, MNAR)
  - `random.txt`: Test set (randomized exposure, unbiased)
  - `sampling_data.txt`: Additional sampling data
- **Usage**: `from probmc.benchmarks.datasets import load_yahoo_r3; X, M = load_yahoo_r3(split='combined')`
- See `probmc/datasets/yahoo_r3.py` for details

### Synthetic
- **Generated on-the-fly**: No download needed
- Uses pyampute library for MCAR/MAR/MNAR missingness patterns
- Supports configurable rank (low-rank for standard cases, full-rank for model mismatch)
- See `probmc/datasets/synthetic.py` for usage

## Dataset Usage by Challenge

Different challenges use different datasets:

- **MCAR**: MovieLens (100k, 1m), Synthetic
- **MAR**: Synthetic (with pyampute), MovieLens (with activity-biased MAR)
- **MNAR**: 
  - Synthetic (with pyampute, value-dependent missingness)
  - **Coat** (real MNAR: self-selected items in train, random items in test)
  - **Yahoo! R3** (real MNAR: self-selected in train, randomized exposure in test)
- **Model Mismatch**: Synthetic (with configurable rank)
- **Data Realism**: MovieLens (with corruptions)
- **Cold-start**: MovieLens (k-shot splits)
- **Uncertainty Quantification**: MovieLens, Coat, Yahoo R3

## Troubleshooting

### Dataset Not Found
If you see a `FileNotFoundError` when loading a dataset:

1. Verify the dataset directory exists: `ls data/<dataset_name>`
2. Check the dataset-specific README for required files
3. Re-download if needed: `probmc data download --dataset movielens`

### Synthetic Dataset Generation
Synthetic datasets are generated on-the-fly and require the `pyampute` library:

1. Install benchmark dependencies: `pip install -e ".[benchmark]"`
2. This will install `pyampute` along with other benchmark dependencies
3. Synthetic datasets are generated with configurable parameters (see `probmc/datasets/synthetic.py`)

## Storage Requirements

Approximate storage requirements:

- MovieLens 100K: ~5 MB
- MovieLens 1M: ~6 MB
- MovieLens 10M: ~100 MB
- MovieLens 20M: ~200 MB
- Coat: ~1 MB
- Yahoo! R3: ~50 MB
- Synthetic: No storage (generated on-the-fly)

Total (all datasets): ~350 MB

## Dataset Citations

When using these datasets in publications, please cite:

- **MovieLens**: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19 (December 2015), 19 pages. DOI=http://dx.doi.org/10.1145/2827872

- **Coat**: Tobias Schnabel, Adith Swaminathan, Ashudeep Singh, Navin Chandak, and Thorsten Joachims. 2016. Recommendations as Treatments: Debiasing Evaluation and Learning. In Proceedings of the 33rd International Conference on Machine Learning (ICML '16). Available at: https://www.cs.cornell.edu/~schnabts/mnar/

- **Yahoo! R3**: Yahoo! Webscope dataset R3 - Yahoo! Music ratings for user preference and recommendation research. Available at: https://www.kaggle.com/datasets/limitiao/yahoor3

