import unittest

import numpy as np

from probmc.core import split_train_test


class TestSplitTrainTest(unittest.TestCase):
    def test_basic_split_shapes_and_disjoint(self) -> None:
        M = np.ones((8, 6))
        train_mask, test_mask = split_train_test(M, test_ratio=0.25, random_state=123)
        self.assertEqual(train_mask.shape, M.shape)
        self.assertEqual(test_mask.shape, M.shape)
        self.assertTrue(np.all((train_mask * test_mask) == 0))
        self.assertTrue(np.allclose(train_mask + test_mask, M))

    def test_invalid_ratio(self) -> None:
        M = np.ones((4, 4))
        with self.assertRaises(ValueError):
            split_train_test(M, test_ratio=0.0)
        with self.assertRaises(ValueError):
            split_train_test(M, test_ratio=2.0)

    def test_no_observed(self) -> None:
        M = np.zeros((5, 5))
        with self.assertRaises(ValueError):
            split_train_test(M, test_ratio=0.2)

    def test_reproducibility(self) -> None:
        M = np.ones((10, 10))
        t1, s1 = split_train_test(M, test_ratio=0.2, random_state=7)
        t2, s2 = split_train_test(M, test_ratio=0.2, random_state=7)
        self.assertTrue(np.allclose(t1, t2))
        self.assertTrue(np.allclose(s1, s2))
