"""
Activity-biased MAR (Missing At Random) mask generator for real data.

Missingness depends on observed factors: user activity and item popularity.
P(observed) = sigmoid(a * log(user_activity) + b * log(item_popularity) + c).

See BM_PLAN §3.2.
"""

import numpy as np


def generate_mar_mask(
    M: np.ndarray,
    target_missing_ratio: float = 0.3,
    random_state: int = 42,
    a: float = 1.0,
    b: float = 1.0,
    c: float = 0.0,
    eps: float = 1e-10,
) -> np.ndarray:
    """
    Generate a MAR mask by subsampling observed entries with activity-biased probabilities.

    User activity = #ratings per user, item popularity = #ratings per item.
    P(observed) = sigmoid(a*log(activity) + b*log(popularity) + c).
    We hide a fraction of observed entries so that missingness is MAR.

    Args:
        M: Binary mask (1 = observed, 0 = missing). MAR is applied to observed entries.
        target_missing_ratio: Target fraction of currently observed entries to hide (0..1).
        random_state: Random seed.
        a: Weight for log(user_activity).
        b: Weight for log(item_popularity).
        c: Bias term.
        eps: Small constant to avoid log(0).

    Returns:
        M_mar: Binary mask same shape as M. Subset of M's observed entries, with
            approximately target_missing_ratio of them flipped to missing.
    """
    if not (0 <= target_missing_ratio < 1):
        raise ValueError(
            f"target_missing_ratio must be in [0, 1), got {target_missing_ratio}"
        )

    rng = np.random.RandomState(random_state)
    n_rows, n_cols = M.shape

    user_activity = np.maximum(M.sum(axis=1).astype(np.float64), 0) + eps
    item_popularity = np.maximum(M.sum(axis=0).astype(np.float64), 0) + eps

    obs_rows, obs_cols = np.where(M == 1)
    n_observed = len(obs_rows)
    if n_observed == 0:
        return M.copy()

    n_hide = int(round(n_observed * target_missing_ratio))
    n_hide = min(n_hide, n_observed - 1)
    if n_hide == 0:
        return M.copy()

    log_act = np.log(user_activity[obs_rows])
    log_pop = np.log(item_popularity[obs_cols])
    logit = a * log_act + b * log_pop + c
    p_obs = 1.0 / (1.0 + np.exp(-np.clip(logit, -50, 50)))
    p_hide = 1.0 - p_obs
    p_hide = np.maximum(p_hide, 1e-12)
    p_hide = p_hide / p_hide.sum()

    hide_idx = rng.choice(n_observed, size=n_hide, replace=False, p=p_hide)
    M_mar = M.copy()
    M_mar[obs_rows[hide_idx], obs_cols[hide_idx]] = 0
    return M_mar
