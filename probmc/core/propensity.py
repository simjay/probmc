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
    method: str = "marginal_item",
    clip_min: float = 0.01,
) -> np.ndarray:
    """
    Estimate propensity scores from the observation mask and return IPS weights.

    Args:
        M: Binary observation mask (1 = observed, 0 = missing), shape (n_users, n_items).
        method: Propensity estimation method.
            - ``"marginal_item"``: p_j = (#users who rated item j) / n_users.
            - ``"marginal_joint"``: p_ij = p_i * p_j where p_i and p_j are
              marginal user and item observation rates.
        clip_min: Minimum propensity value to prevent extreme weights.

    Returns:
        W: IPS weight matrix (same shape as M), W[i,j] = 1 / max(p_ij, clip_min).
    """
    if method == "marginal_item":
        n_users = M.shape[0]
        p_item = M.sum(axis=0) / n_users  # shape (n_items,)
        p_item = np.clip(p_item, clip_min, None)
        W = np.broadcast_to(1.0 / p_item[np.newaxis, :], M.shape).copy()

    elif method == "marginal_joint":
        n_users, n_items = M.shape
        p_user = M.sum(axis=1) / n_items  # shape (n_users,)
        p_item = M.sum(axis=0) / n_users  # shape (n_items,)
        p_user = np.clip(p_user, clip_min, None)
        p_item = np.clip(p_item, clip_min, None)
        p_joint = p_user[:, np.newaxis] * p_item[np.newaxis, :]
        p_joint = np.clip(p_joint, clip_min, None)
        W = 1.0 / p_joint

    else:
        raise ValueError(
            f"Unknown propensity method: '{method}'. "
            "Must be one of: 'marginal_item', 'marginal_joint'."
        )

    return W
