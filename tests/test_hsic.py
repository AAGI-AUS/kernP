"""Tests for HSIC independence test."""

import numpy as np
import pytest
from kernp import hsic_test, KernelTestResult


def test_detects_linear_dependence(dependent_xy):
    x, y = dependent_xy
    result = hsic_test(x, y, n_permutations=200, seed=1)
    assert isinstance(result, KernelTestResult)
    assert result.method == "HSIC"
    assert result.p_value < 0.05


def test_does_not_reject_independence(independent_xy):
    x, y = independent_xy
    result = hsic_test(x, y, n_permutations=200, seed=1)
    assert result.p_value > 0.05


def test_detects_nonlinear_dependence(rng):
    n = 300
    x = rng.normal(size=n)
    y = x**2 + rng.normal(size=n, scale=0.3)
    result = hsic_test(x, y, n_permutations=200, seed=1)
    assert result.p_value < 0.05


def test_input_validation():
    with pytest.raises(ValueError, match="same number"):
        hsic_test(np.ones(10), np.ones(20))
    with pytest.raises(ValueError, match="at least 10"):
        hsic_test(np.ones(5), np.ones(5))


def test_repr(independent_xy):
    x, y = independent_xy
    result = hsic_test(x, y, n_permutations=50, seed=1)
    s = repr(result)
    assert "HSIC" in s
    assert "P-value" in s
