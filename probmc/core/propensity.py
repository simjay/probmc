"""
Propensity estimation for IPS (Inverse Propensity Scoring) weighting.

Converts an observation mask M into an IPS weight matrix W, where
W[i,j] = 1/p_ij and p_ij is the estimated probability that entry (i,j)
is observed.  Under MNAR, observed entries are a biased sample; IPS
reweights them so that the weighted sample represents the full population.
"""

import numpy as np


def estimate_propensities(
    M: np.ndarray,
    clip_min: float = 0.01,
) -> np.ndarray:
    """
    Estimate propensity scores from the observation mask and return IPS weights.

    Uses marginal-item propensity estimation following Schnabel et al. (2016):
    p_j = (#users who rated item j) / n_users.

    Args:
        M: Binary observation mask (1 = observed, 0 = missing), shape (n_users, n_items).
        clip_min: Minimum propensity value to prevent extreme weights.

    Returns:
        W: IPS weight matrix (same shape as M), W[i,j] = 1 / max(p_j, clip_min).
    """
    n_users = M.shape[0]
    p_item = M.sum(axis=0) / n_users  # shape (n_items,)
    p_item = np.clip(p_item, clip_min, None)
    W = np.broadcast_to(1.0 / p_item[np.newaxis, :], M.shape).copy()

    return W
