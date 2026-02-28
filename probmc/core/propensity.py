"""
Propensity estimation for IPS (Inverse Propensity Scoring) weighting.

Converts an observation mask M into an IPS weight matrix W, where
W[i,j] = 1/p_ij and p_ij is the estimated probability that entry (i,j)
is observed.  Under MNAR, observed entries are a biased sample; IPS
reweights them so that the weighted sample represents the full population.
"""

from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression


def estimate_propensities(
    M: np.ndarray,
    clip_min: float = 0.01,
) -> np.ndarray:
    """
    Estimate propensity scores from the observation mask and return SNIPS weights.

    Uses marginal-item propensity estimation following Schnabel et al. (2016):
    p_j = (#users who rated item j) / n_users.  The raw propensities are then
    passed through :func:`compute_snips_weights` for clipping and
    self-normalisation, keeping the weight scale consistent with the
    logistic propensity estimator.

    Args:
        M: Binary observation mask (1 = observed, 0 = missing), shape (n_users, n_items).
        clip_min: Minimum propensity value to prevent extreme weights.

    Returns:
        W: SNIPS weight matrix (same shape as M).
    """
    n_users = M.shape[0]
    p_item = M.sum(axis=0) / n_users  # shape (n_items,)
    P_hat = np.broadcast_to(p_item[np.newaxis, :], M.shape).copy()

    return compute_snips_weights(P_hat, clip_min)


def estimate_propensities_logistic(
    M: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    clip_min: float = 0.01,
    max_samples: int = 200_000,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Estimate per-entry propensity scores via logistic regression on latent factors.

    Fits P(M_ij = 1 | U_i, V_j) using the concatenated latent factors
    [U_i; V_j] as features.  For large matrices the training set is
    subsampled: all observed entries plus an equal-sized random sample
    of unobserved entries, capped at ``max_samples`` total.

    Args:
        M: Binary observation mask, shape (n_users, n_items).
        U: User latent factors, shape (n_users, rank).
        V: Item latent factors, shape (n_items, rank).
        clip_min: Floor for propensity estimates to prevent extreme weights.
        max_samples: Maximum training pairs for logistic regression.
        random_state: Random seed for reproducibility.

    Returns:
        W: IPS weight matrix (same shape as M), self-normalised so that
           observed-entry weights sum to the number of observed entries.
    """
    rng = np.random.RandomState(random_state)
    n_users, n_items = M.shape

    obs_rows, obs_cols = np.where(M == 1)
    mis_rows, mis_cols = np.where(M == 0)

    n_obs = len(obs_rows)
    n_mis = len(mis_rows)

    n_pos = min(n_obs, max_samples // 2)
    n_neg = min(n_mis, max_samples - n_pos)

    if n_pos < n_obs:
        idx = rng.choice(n_obs, size=n_pos, replace=False)
        obs_rows_s, obs_cols_s = obs_rows[idx], obs_cols[idx]
    else:
        obs_rows_s, obs_cols_s = obs_rows, obs_cols

    if n_neg < n_mis:
        idx = rng.choice(n_mis, size=n_neg, replace=False)
        mis_rows_s, mis_cols_s = mis_rows[idx], mis_cols[idx]
    else:
        mis_rows_s, mis_cols_s = mis_rows, mis_cols

    rows = np.concatenate([obs_rows_s, mis_rows_s])
    cols = np.concatenate([obs_cols_s, mis_cols_s])
    labels = np.concatenate([np.ones(len(obs_rows_s)), np.zeros(len(mis_rows_s))])

    features = np.column_stack([U[rows], V[cols]])

    clf = LogisticRegression(max_iter=500, solver="lbfgs", random_state=random_state)
    clf.fit(features, labels)

    all_rows = np.repeat(np.arange(n_users), n_items)
    all_cols = np.tile(np.arange(n_items), n_users)

    P_hat = np.empty(n_users * n_items, dtype=np.float64)
    chunk_size = max_samples
    for start in range(0, len(all_rows), chunk_size):
        end = min(start + chunk_size, len(all_rows))
        feat_chunk = np.column_stack([U[all_rows[start:end]], V[all_cols[start:end]]])
        P_hat[start:end] = clf.predict_proba(feat_chunk)[:, 1]

    P_hat = P_hat.reshape(n_users, n_items)

    return compute_snips_weights(P_hat, clip_min)


def compute_snips_weights(
    P_hat: np.ndarray,
    clip_min: float = 0.01,
) -> np.ndarray:
    """
    Compute self-normalised IPS (SNIPS) weights from propensity estimates.

    Clips propensities at ``clip_min``, inverts, then self-normalises so
    that the weights sum to the total number of entries.  Self-normalisation
    reduces variance compared to raw IPS weights.

    Args:
        P_hat: Propensity matrix, shape (n_users, n_items).
        clip_min: Floor for propensity values.

    Returns:
        W: SNIPS weight matrix (same shape as P_hat).
    """
    P_clipped = np.clip(P_hat, clip_min, None)
    W = 1.0 / P_clipped
    W *= W.size / W.sum()
    return W
