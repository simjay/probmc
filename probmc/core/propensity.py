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
    Estimate propensity scores from the observation mask and return SNIPS weights.

    Uses marginal-item propensity estimation following Schnabel et al. (2016):
    p_j = (#users who rated item j) / n_users.  The raw propensities are then
    passed through :func:`compute_snips_weights` for clipping and
    self-normalisation.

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
