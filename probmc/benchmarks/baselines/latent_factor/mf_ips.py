"""
MF-IPS (IPS-weighted Matrix Factorization) baseline.

The core SGD training loop (user/item embeddings with IPS-weighted MSE loss)
is adapted from RecBole-Debias:

    https://github.com/JingsenZhang/Recbole-Debias/blob/master/
        recbole_debias/model/debiased_recommender/mf_ips.py

    Author:  Jingsen Zhang (zhangjingsen@ruc.edu.cn)
    License: MIT
    Copyright (c) 2022 Jingsen Zhang

    Paper:   Schnabel, T., Swaminathan, A., Singh, A., Chandak, N.,
             & Joachims, T. (2016).
             "Recommendations as Treatments: Debiasing Learning and
             Evaluation."
             Proceedings of the 33rd International Conference on Machine
             Learning (ICML 2016).

Adaptations from RecBole-Debias to probmc's Baseline interface:
  - Removed RecBole framework dependencies (config, dataset, interaction)
  - Input is (X, M) numpy arrays instead of RecBole interaction objects
  - Propensity estimation uses probmc.core.propensity.estimate_propensities
  - predict() returns a full matrix via U @ V.T
"""

from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from probmc.benchmarks.baselines.base import Baseline
from probmc.core.propensity import estimate_propensities


class _MFIPSModel(nn.Module):
    """
    Minimal MF model: prediction = user_emb(u) . item_emb(i).

    Mirrors RecBole-Debias MF_IPS.forward() with xavier_normal init.
    """

    def __init__(self, n_users: int, n_items: int, embedding_size: int) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, embedding_size)
        self.item_embedding = nn.Embedding(n_items, embedding_size)
        self.apply(self._xavier_normal_init)

    @staticmethod
    def _xavier_normal_init(module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            nn.init.xavier_normal_(module.weight)

    def forward(
        self, users: torch.Tensor, items: torch.Tensor
    ) -> torch.Tensor:
        user_e = self.user_embedding(users)
        item_e = self.item_embedding(items)
        return torch.mul(user_e, item_e).sum(dim=1)


class MFIPSBaseline(Baseline):
    """
    IPS-weighted Matrix Factorization (Schnabel et al., 2016).

    Core training logic adapted from RecBole-Debias (MIT license).
    Per-entry MSE is weighted by ``1 / (propensity + 1e-7)`` following
    the original RecBole-Debias implementation.
    """

    def __init__(
        self,
        n_factors: int = 10,
        n_epochs: int = 50,
        lr: float = 0.01,
        lambda_reg: float = 0.02,
        propensity_method: str = "marginal_item",
        propensity_clip: float = 0.01,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.lambda_reg = lambda_reg
        self.propensity_method = propensity_method
        self.propensity_clip = propensity_clip
        self.random_state = random_state
        self._model: Optional[_MFIPSModel] = None
        self._n_users: int = 0
        self._n_items: int = 0

    def fit(self, X: np.ndarray, M: np.ndarray) -> "MFIPSBaseline":
        torch.manual_seed(self.random_state)

        self._n_users, self._n_items = X.shape

        # Estimate propensity scores (raw probabilities, not 1/p)
        # estimate_propensities returns W = 1/p already, so invert back
        W_inv = estimate_propensities(
            M, method=self.propensity_method, clip_min=self.propensity_clip
        )
        propensity = 1.0 / W_inv

        obs_rows, obs_cols = np.where(M == 1)
        ratings = X[obs_rows, obs_cols].astype(np.float32)
        # Per-observation propensity (raw p_ij, not inverted)
        p_obs = propensity[obs_rows, obs_cols].astype(np.float32)

        users_t = torch.from_numpy(obs_rows.astype(np.int64))
        items_t = torch.from_numpy(obs_cols.astype(np.int64))
        ratings_t = torch.from_numpy(ratings)
        propensity_t = torch.from_numpy(p_obs)

        self._model = _MFIPSModel(self._n_users, self._n_items, self.n_factors)
        optimizer = torch.optim.SGD(
            self._model.parameters(), lr=self.lr, weight_decay=self.lambda_reg
        )
        loss_fn = nn.MSELoss(reduction="none")

        self._model.train()
        n_obs = len(ratings)
        batch_size = min(4096, n_obs)

        for _ in range(self.n_epochs):
            perm = torch.randperm(n_obs)
            for start in range(0, n_obs, batch_size):
                idx = perm[start: start + batch_size]
                output = self._model(users_t[idx], items_t[idx])
                # RecBole-Debias: mean(1 / (weight + 1e-7) * mse_loss)
                per_sample_loss = loss_fn(output, ratings_t[idx])
                loss = torch.mean(
                    1.0 / (propensity_t[idx] + 1e-7) * per_sample_loss
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self._model.eval()
        self.is_fitted = True
        return self

    def predict(
        self, X: np.ndarray, M: np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        if not self.is_fitted or self._model is None:
            raise ValueError("Model must be fitted before prediction")

        with torch.no_grad():
            U = self._model.user_embedding.weight.numpy()
            V = self._model.item_embedding.weight.numpy()
        return U @ V.T

    @property
    def method_name(self) -> str:
        return "mf_ips"
