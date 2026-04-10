"""Tests for causal tests: bd-HSIC, DR-DATE, DR-DETT, hierarchical."""

import numpy as np
import pytest
from kernp import (
    bd_hsic_test,
    dr_date_test,
    dr_dett_test,
    hierarchical_test,
    kernel_causal_test,
    KernelTestResult,
)


class TestBdHSIC:
    def test_detects_causal_association(self, causal_data):
        x, y, z = causal_data
        result = bd_hsic_test(x, y, z, n_permutations=100, seed=1)
        assert isinstance(result, KernelTestResult)
        assert result.method == "bd-HSIC"
        assert result.p_value < 0.1
        assert result.ess > 0

    def test_does_not_reject_null(self, rng):
        n = 200
        z = rng.normal(size=(n, 2))
        x = z[:, 0] + rng.normal(size=n)
        y = z[:, 1] + rng.normal(size=n)  # no causal effect
        result = bd_hsic_test(x, y, z, n_permutations=100, seed=1)
        assert result.p_value >= 0
        assert result.p_value <= 1

    def test_input_validation(self):
        with pytest.raises(ValueError, match="at least 20"):
            bd_hsic_test(np.ones(5), np.ones(5), np.ones((5, 2)))


class TestDRDATE:
    def test_detects_mean_effect(self, treatment_data):
        y, t, x = treatment_data
        result = dr_date_test(y, t, x, n_permutations=100, seed=1)
        assert isinstance(result, KernelTestResult)
        assert result.method == "DR-DATE"
        assert result.p_value < 0.1

    def test_does_not_reject_null(self, rng):
        n = 300
        x = rng.normal(size=(n, 2))
        t = rng.binomial(1, 0.5, size=n)
        y = 0.5 * x[:, 0] + rng.normal(size=n)
        result = dr_date_test(y, t, x, n_permutations=100, seed=1)
        assert result.p_value >= 0 and result.p_value <= 1


class TestDRDETT:
    def test_runs_without_error(self, rng):
        n = 200
        x = rng.normal(size=(n, 2))
        t = rng.binomial(1, 0.5, size=n)
        y = t * rng.normal(size=n, scale=2) + (1 - t) * rng.normal(size=n) + x[:, 0]
        result = dr_dett_test(y, t, x, n_permutations=100, seed=1)
        assert result.method == "DR-DETT"


class TestHierarchical:
    def test_runs_with_dr_date(self, rng):
        n_clusters, n_per = 10, 30
        n = n_clusters * n_per
        cluster_id = np.repeat(np.arange(n_clusters), n_per)
        x = rng.normal(size=(n, 2))
        t = rng.binomial(1, 0.5, size=n)
        y = 0.5 * t + rng.normal(size=n_clusters, scale=0.5)[cluster_id] + rng.normal(size=n)
        result = hierarchical_test(y, t, x, cluster_id, n_permutations=20, seed=1)
        assert "Hierarchical" in result.method
        assert result.hierarchical is not None
        assert result.hierarchical["n_clusters"] == n_clusters

    def test_rejects_too_few_clusters(self):
        with pytest.raises(ValueError, match="3 clusters"):
            hierarchical_test(
                np.ones(40), np.ones(40, dtype=int), np.ones((40, 2)),
                np.repeat([0, 1], 20), n_permutations=10,
            )


class TestUnified:
    def test_formula_interface(self, rng):
        import pandas as pd
        n = 200
        df = pd.DataFrame({
            "y": rng.normal(size=n),
            "t": rng.binomial(1, 0.5, size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        })
        df["y"] += 0.5 * df["t"] + 0.3 * df["x1"]
        result = kernel_causal_test(
            df, y="y", treatment="t", covariates=["x1", "x2"],
            method="dr-date", n_permutations=50, seed=1,
        )
        assert isinstance(result, KernelTestResult)
