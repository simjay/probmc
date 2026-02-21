"""
NeuMF (Neural Matrix Factorization) baseline method.

Wrapper around Cornac's NeuMF architecture (PyTorch backend), adapted for
explicit rating prediction.  The original NeuMF [He et al., 2017] was designed
for implicit feedback (sigmoid + BCE with negative sampling); here we replace
the loss with MSE and bypass the sigmoid output for direct rating regression,
following standard practice for explicit-feedback benchmarks.

Reference
---------
He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017).
"Neural Collaborative Filtering."  WWW 2017.
https://dl.acm.org/doi/10.1145/3038912.3052569

Library
-------
Cornac — https://cornac.preferred.ai/
Architecture: cornac.models.ncf.backend_pt.NeuMF
"""

from typing import Any

import numpy as np

from probmc.benchmarks.baselines.base import Baseline


class NeuMFBaseline(Baseline):
    """
    NeuMF baseline using Cornac's NeuMF architecture (PyTorch backend).

    Adapts Cornac's implicit-feedback NeuMF for explicit rating prediction
    by replacing BCE loss with MSE and bypassing the sigmoid output activation.

    Parameters
    ----------
    num_factors : int
        Embedding size for the GMF branch.  Must equal ``layers[-1]``
        (Cornac constraint).
    layers : list[int]
        MLP layer sizes.  ``layers[0] // 2`` determines the MLP embedding
        size; ``layers[-1]`` must equal *num_factors*.
    learning_rate : float
        Learning rate for Adam optimiser.
    epochs : int
        Number of training epochs.
    batch_size : int
        Mini-batch size.
    random_state : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        num_factors: int = 8,
        layers: list[int] | None = None,
        learning_rate: float = 0.001,
        epochs: int = 10,
        batch_size: int = 256,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.num_factors = num_factors
        self.layers = list(layers) if layers is not None else [32, 16, 8]
        # Cornac enforces layers[-1] == num_factors
        if self.layers[-1] != self.num_factors:
            self.layers.append(self.num_factors)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self._model: Any = None
        self.X_shape: tuple[int, int] | None = None
        self._global_mean: float = 0.0

    # ------------------------------------------------------------------
    # Internal: forward pass WITHOUT sigmoid (regression output)
    # ------------------------------------------------------------------
    @staticmethod
    def _forward_regression(model: Any, users: Any, items: Any) -> Any:
        """
        Forward pass that returns the raw linear logit instead of sigmoid.

        Cornac's ``NeuMF.forward`` applies sigmoid at the end, which squashes
        output to [0, 1].  For explicit-rating regression we need unbounded
        real-valued predictions, so we replicate the forward path up to (and
        including) the final linear layer but skip the sigmoid.
        """
        import torch

        h_gmf = model.gmf.h(users, items)       # (batch, num_factors)
        h_mlp = model.mlp.h(users, items)        # (batch, layers[-1])
        h = torch.cat([h_gmf, h_mlp], dim=-1)    # (batch, 2 * num_factors)
        output = model.logit(h).view(-1)          # (batch,)
        return output

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, M: np.ndarray) -> "NeuMFBaseline":
        """
        Fit NeuMF model using MSE on observed explicit ratings.

        Args:
            X: Data matrix
            M: Binary mask (1 = observed, 0 = missing)

        Returns:
            Self for chaining
        """
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        # Prevent deadlock with OpenBLAS/OpenMP thread pools created by
        # numpy-heavy baselines (e.g. softimpute) that run before NeuMF
        # in the benchmark pipeline.
        torch.set_num_threads(1)

        from cornac.models.ncf.backend_pt import NeuMF as NeuMFNet

        self.X_shape = X.shape
        m, n = X.shape

        observed = M.astype(bool)
        self._global_mean = float(X[observed].mean()) if observed.sum() > 0 else 0.0

        # --- prepare training triplets (user, item, rating) ---------------
        rows_idx, cols_idx = np.where(observed)
        ratings = X[rows_idx, cols_idx].astype(np.float32)

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        dataset = TensorDataset(
            torch.tensor(rows_idx, dtype=torch.long),
            torch.tensor(cols_idx, dtype=torch.long),
            torch.tensor(ratings, dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # --- build Cornac NeuMF architecture (PyTorch) --------------------
        device = torch.device("cpu")  # CPU for cross-architecture reliability
        self._model = NeuMFNet(
            num_users=m,
            num_items=n,
            num_factors=self.num_factors,
            layers=self.layers,
            act_fn="relu",
        ).to(device)

        # --- train with MSE (explicit ratings) instead of BCE (implicit) --
        optimizer = torch.optim.Adam(
            self._model.parameters(), lr=self.learning_rate
        )
        loss_fn = nn.MSELoss()

        self._model.train()
        for _epoch in range(self.epochs):
            for batch_users, batch_items, batch_ratings in loader:
                batch_users = batch_users.to(device)
                batch_items = batch_items.to(device)
                batch_ratings = batch_ratings.to(device)

                preds = self._forward_regression(
                    self._model, batch_users, batch_items
                )
                loss = loss_fn(preds, batch_ratings)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self.is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------
    def predict(
        self,
        X: np.ndarray,
        M: np.ndarray,
        eval_mask: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """
        Predict missing values.

        Args:
            X: Input matrix
            M: Binary mask (not used, kept for interface consistency)
            eval_mask: If provided, only predict these entries.

        Returns:
            Completed matrix
        """
        if not self.is_fitted or self._model is None:
            raise ValueError("Model must be fitted before prediction")

        import torch

        m, n = self.X_shape  # type: ignore[misc]
        device = next(self._model.parameters()).device

        # Determine which entries to predict
        if eval_mask is not None:
            pred_rows, pred_cols = np.where(eval_mask == 1)
        else:
            pred_rows = np.repeat(np.arange(m), n)
            pred_cols = np.tile(np.arange(n), m)

        if len(pred_rows) == 0:
            return np.full((m, n), self._global_mean, dtype=np.float64)

        X_pred = np.full((m, n), self._global_mean, dtype=np.float64)

        # Predict in batches (no sigmoid — raw regression scores)
        self._model.eval()
        batch_size = self.batch_size * 4
        with torch.no_grad():
            for start in range(0, len(pred_rows), batch_size):
                end = min(start + batch_size, len(pred_rows))
                batch_users = torch.tensor(
                    pred_rows[start:end], dtype=torch.long
                ).to(device)
                batch_items = torch.tensor(
                    pred_cols[start:end], dtype=torch.long
                ).to(device)

                scores = (
                    self._forward_regression(self._model, batch_users, batch_items)
                    .cpu()
                    .numpy()
                )
                scores = np.nan_to_num(
                    scores,
                    nan=self._global_mean,
                    posinf=self._global_mean,
                    neginf=self._global_mean,
                )
                X_pred[pred_rows[start:end], pred_cols[start:end]] = scores

        return X_pred

    @property
    def method_name(self) -> str:
        """Return method name."""
        return "neumf"
