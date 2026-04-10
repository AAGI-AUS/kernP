"""Tests for kernel infrastructure."""

import numpy as np
import pytest
from kernp import KernelSpec, kernel_matrix, select_bandwidth, effective_sample_size


class TestKernelSpec:
    def test_default_is_rbf_median(self):
        k = KernelSpec()
        assert k.type == "rbf"
        assert k.bandwidth == "median"

    def test_linear(self):
        k = KernelSpec("linear")
        assert k.type == "linear"

    def test_matern_nu(self):
        k = KernelSpec("matern", nu=1.5)
        assert k.nu == 1.5

    def test_invalid_bandwidth(self):
        with pytest.raises(ValueError):
            KernelSpec("rbf", bandwidth=-1.0)

    def test_invalid_nu(self):
        with pytest.raises(ValueError):
            KernelSpec("matern", nu=-1.0)


class TestKernelMatrix:
    def test_shape_symmetric(self, sample_2d):
        K = kernel_matrix(sample_2d)
        assert K.shape == (100, 100)

    def test_shape_asymmetric(self, rng):
        x = rng.normal(size=(50, 2))
        y = rng.normal(size=(30, 2))
        K = kernel_matrix(x, y)
        assert K.shape == (50, 30)

    def test_rbf_symmetric_and_psd(self, rng):
        x = rng.normal(size=(50, 2))
        K = kernel_matrix(x, kernel=KernelSpec("rbf", bandwidth=1.0))
        np.testing.assert_allclose(K, K.T, atol=1e-10)
        np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-10)
        eigvals = np.linalg.eigvalsh(K)
        assert np.all(eigvals > -1e-10)

    def test_linear_kernel(self, rng):
        x = rng.normal(size=(10, 3))
        y = rng.normal(size=(5, 3))
        K = kernel_matrix(x, y, kernel=KernelSpec("linear"))
        np.testing.assert_allclose(K, x @ y.T, atol=1e-10)

    def test_polynomial_kernel(self, rng):
        x = rng.normal(size=(10, 2))
        K = kernel_matrix(x, kernel=KernelSpec("polynomial", degree=2, offset=1.0))
        expected = (x @ x.T + 1.0) ** 2
        np.testing.assert_allclose(K, expected, atol=1e-10)

    def test_mismatched_dims_raises(self):
        x = np.ones((10, 2))
        y = np.ones((10, 3))
        with pytest.raises(ValueError, match="same number of columns"):
            kernel_matrix(x, y)


class TestBandwidth:
    def test_median_positive(self, sample_2d):
        bw = select_bandwidth(sample_2d, "median")
        assert isinstance(bw, float)
        assert bw > 0

    def test_scott(self, sample_2d):
        bw = select_bandwidth(sample_2d, "scott")
        assert bw > 0


class TestESS:
    def test_uniform_weights(self):
        assert effective_sample_size(np.ones(100)) == pytest.approx(100.0)

    def test_concentrated_weight(self):
        w = np.zeros(100)
        w[0] = 100.0
        assert effective_sample_size(w) == pytest.approx(1.0)
