"""
Cross-validation utilities for matrix completion.

Pure data splitting - no experiment or model logic.
"""

from typing import Iterator, Tuple

import numpy as np


class KFoldSplitter:
    """
    K-fold cross-validation for matrix completion.

    Splits OBSERVED entries (not entire matrix) into K folds.
    Pure data utility - no dependencies on Experiment class.

    Example:
        from probmc.core.validator import KFoldSplitter

        splitter = KFoldSplitter(n_folds=5)
        for train_mask, test_mask in splitter.split(X, M):
            # train_mask: 80% of observed entries
            # test_mask: 20% of observed entries
            model.fit(X, train_mask)
            score = evaluate(model, X, test_mask)
    """

    def __init__(self, n_folds: int = 5, shuffle: bool = True, random_state: int = 42):
        """
        Initialize K-fold splitter.

        Args:
            n_folds: Number of folds
            shuffle: Whether to shuffle observed indices before splitting
            random_state: Random seed for reproducibility
        """
        if n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {n_folds}")

        self.n_folds = n_folds
        self.shuffle = shuffle
        self.random_state = random_state

    def split(
        self, X: np.ndarray, M: np.ndarray
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Split observed entries into train/test folds.

        Args:
            X: Data matrix (n_rows × n_cols)
            M: Mask (1 = observed, 0 = missing)

        Yields:
            (train_mask, test_mask) pairs for each fold
            - train_mask: M with test fold entries set to 0
            - test_mask: Binary mask with only test fold entries as 1

        Raises:
            ValueError: If M has no observed entries or fewer than n_folds entries
        """
        # Get indices of observed entries
        observed_indices = np.where(M == 1)
        n_observed = len(observed_indices[0])

        if n_observed == 0:
            raise ValueError("Mask M has no observed entries (all zeros)")

        if n_observed < self.n_folds:
            raise ValueError(
                f"Not enough observed entries ({n_observed}) for "
                f"{self.n_folds}-fold cross-validation"
            )

        # Create array of indices for easier manipulation
        indices = np.arange(n_observed)

        # Shuffle if requested
        if self.shuffle:
            rng = np.random.RandomState(self.random_state)
            rng.shuffle(indices)

        # Split into K folds
        fold_size = n_observed // self.n_folds

        for fold in range(self.n_folds):
            # Create test mask for this fold
            test_mask = np.zeros_like(M)

            # Determine test indices for this fold
            start_idx = fold * fold_size
            if fold == self.n_folds - 1:
                # Last fold gets remaining entries
                end_idx = n_observed
            else:
                end_idx = (fold + 1) * fold_size

            # Get test fold indices
            test_fold_indices = indices[start_idx:end_idx]

            # Map to matrix coordinates
            test_rows = observed_indices[0][test_fold_indices]
            test_cols = observed_indices[1][test_fold_indices]
            test_mask[test_rows, test_cols] = 1

            # Train mask is all observed except test
            train_mask = M.copy()
            train_mask[test_rows, test_cols] = 0

            yield train_mask, test_mask

    def get_n_splits(self) -> int:
        """
        Get number of splits.

        Returns:
            Number of train/test splits
        """
        return self.n_folds


class StratifiedSplitter:
    """
    Stratified splitting for matrix completion.

    Ensures each fold maintains similar sparsity patterns across rows/columns.
    Useful when data has heterogeneous observation patterns.
    """

    def __init__(
        self, n_folds: int = 5, stratify_by: str = "row", random_state: int = 42
    ):
        """
        Initialize stratified splitter.

        Args:
            n_folds: Number of folds
            stratify_by: 'row' or 'column' - dimension to stratify on
            random_state: Random seed for reproducibility
        """
        if n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {n_folds}")

        if stratify_by not in ["row", "column"]:
            raise ValueError(
                f"stratify_by must be 'row' or 'column', got {stratify_by}"
            )

        self.n_folds = n_folds
        self.stratify_by = stratify_by
        self.random_state = random_state

    def split(
        self, X: np.ndarray, M: np.ndarray
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Split observed entries with stratification.

        Args:
            X: Data matrix
            M: Mask

        Yields:
            (train_mask, test_mask) pairs for each fold
        """
        rng = np.random.RandomState(self.random_state)

        # Get observed indices
        observed_indices = np.where(M == 1)
        n_observed = len(observed_indices[0])

        if n_observed < self.n_folds:
            raise ValueError(
                f"Not enough observed entries ({n_observed}) for "
                f"{self.n_folds}-fold cross-validation"
            )

        # Stratify by row or column
        if self.stratify_by == "row":
            strata = observed_indices[0]  # Row indices
        else:
            strata = observed_indices[1]  # Column indices

        # Group indices by stratum
        unique_strata = np.unique(strata)

        # Assign each stratum's observations to folds
        fold_assignments = np.zeros(n_observed, dtype=int)

        for stratum in unique_strata:
            stratum_mask = strata == stratum
            stratum_indices = np.where(stratum_mask)[0]
            _ = len(stratum_indices)

            # Shuffle within stratum
            rng.shuffle(stratum_indices)

            # Assign to folds
            for i, idx in enumerate(stratum_indices):
                fold_assignments[idx] = i % self.n_folds

        # Yield splits
        for fold in range(self.n_folds):
            test_mask = np.zeros_like(M)

            # Get test indices for this fold
            test_fold_indices = np.where(fold_assignments == fold)[0]

            test_rows = observed_indices[0][test_fold_indices]
            test_cols = observed_indices[1][test_fold_indices]
            test_mask[test_rows, test_cols] = 1

            # Train mask
            train_mask = M.copy()
            train_mask[test_rows, test_cols] = 0

            yield train_mask, test_mask


# split_train_test has been moved to probmc.core.split
