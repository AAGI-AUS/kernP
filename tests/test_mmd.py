"""Tests for MMD two-sample test."""

import numpy as np
import pytest
from kernp import mmd_test, KernelTestResult


def test_detects_different_distributions(rng):
    x = rng.normal(size=(100, 2))
    y = rng.normal(loc=1.0, size=(100, 2))
    result = mmd_test(x, y, n_permutations=200, seed=1)
    assert isinstance(result, KernelTestResult)
    assert result.method == "MMD"
    assert result.p_value < 0.05


def test_does_not_reject_same_distribution(rng):
    x = rng.normal(size=(100, 2))
    y = rng.normal(size=(100, 2))
    result = mmd_test(x, y, n_permutations=200, seed=1)
    assert result.p_value > 0.05


def test_detects_variance_difference(rng):
    x = rng.normal(scale=1.0, size=(100, 2))
    y = rng.normal(scale=3.0, size=(100, 2))
    result = mmd_test(x, y, n_permutations=200, seed=1)
    assert result.p_value < 0.05


def test_input_validation():
    with pytest.raises(ValueError, match="same number of columns"):
        mmd_test(np.ones((10, 2)), np.ones((10, 3)))
    with pytest.raises(ValueError, match="at least 5"):
        mmd_test(np.ones((3, 2)), np.ones((10, 2)))
