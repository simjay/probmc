"""
MF-IPS (IPS-weighted Matrix Factorization) baseline.

Faithful re-implementation of MF_IPS from RecBole-Debias, matching its
default optimizer (Adam), learning rate (0.001), weight_decay (0.0), and
propensity normalization (count / max_count):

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
  - Item-popularity propensity computed inline (count / max_count)^eta
  - predict() returns a full matrix via U @ V.T
"""

from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from probmc.benchmarks.baselines.base import Baseline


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

    Faithful adaptation of RecBole-Debias MF_IPS (MIT license).
    Optimizer, learning rate, weight decay, and propensity normalization
    all match RecBole-Debias defaults.
    """

    def __init__(
        self,
        n_factors: int = 10,
        n_epochs: int = 200,
        lr: float = 0.001,
        weight_decay: float = 0.0,
        eta: float = 1.0,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.eta = eta
        self.random_state = random_state
        self._model: Optional[_MFIPSModel] = None
        self._n_users: int = 0
        self._n_items: int = 0

    def fit(self, X: np.ndarray, M: np.ndarray) -> "MFIPSBaseline":
        torch.manual_seed(self.random_state)

        self._n_users, self._n_items = X.shape

        # RecBole-Debias propensity: p_j = (count_j / max_count)^eta
        item_counts = np.asarray(M.sum(axis=0)).ravel().astype(np.float64)
        max_count = item_counts.max()
        if max_count == 0:
            max_count = 1.0
        p_item = np.power(item_counts / max_count, self.eta).astype(np.float32)

        obs_rows, obs_cols = np.where(M == 1)
        ratings = X[obs_rows, obs_cols].astype(np.float32)
        p_obs = p_item[obs_cols]

        users_t = torch.from_numpy(obs_rows.astype(np.int64))
        items_t = torch.from_numpy(obs_cols.astype(np.int64))
        ratings_t = torch.from_numpy(ratings)
        propensity_t = torch.from_numpy(p_obs)

        self._model = _MFIPSModel(self._n_users, self._n_items, self.n_factors)
        optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        loss_fn = nn.MSELoss(reduction="none")

        self._model.train()
        n_obs = len(ratings)
        batch_size = min(2048, n_obs)

        for _ in range(self.n_epochs):
            perm = torch.randperm(n_obs)
            for start in range(0, n_obs, batch_size):
                idx = perm[start: start + batch_size]
                output = self._model(users_t[idx], items_t[idx])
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
