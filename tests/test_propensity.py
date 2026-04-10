"""Tests for propensity and density ratio estimation."""

import numpy as np
import pytest
from kernp import estimate_propensity, estimate_density_ratio, assess_overlap


def test_propensity_valid_scores(rng):
    n = 200
    x = rng.normal(size=(n, 2))
    logit_p = 0.5 * x[:, 0]
    t = rng.binomial(1, 1 / (1 + np.exp(-logit_p)))
    ps = estimate_propensity(t, x, cross_fit=False, seed=1)
    assert ps.n == n
    assert len(ps.scores) == n
    assert np.all(ps.scores >= 0.01)
    assert np.all(ps.scores <= 0.99)


def test_propensity_cross_fit(rng):
    n = 200
    x = rng.normal(size=(n, 2))
    t = rng.binomial(1, 0.5, size=n)
    ps = estimate_propensity(t, x, cross_fit=True, n_folds=3, seed=1)
    assert len(ps.scores) == n


def test_propensity_rejects_non_binary():
    with pytest.raises(ValueError, match="binary"):
        estimate_propensity(np.array([0, 1, 2]), np.ones((3, 1)))


def test_density_ratio(rng):
    n = 150
    z = rng.normal(size=(n, 2))
    x = z[:, 0] + rng.normal(size=n)
    dr = estimate_density_ratio(x, z, seed=1)
    assert dr.n == n
    assert len(dr.weights) == n
    assert dr.ess > 0
    assert dr.ess <= n


def test_overlap_assessment(rng):
    scores = np.concatenate([rng.uniform(0.3, 0.7, 50), rng.uniform(0.3, 0.7, 50)])
    treatment = np.concatenate([np.ones(50), np.zeros(50)])
    ov = assess_overlap(scores, treatment)
    assert not ov.overlap_warning


def test_effective_sample_size():
    from kernp import effective_sample_size
    assert effective_sample_size(np.ones(100)) == pytest.approx(100.0)
    w = np.zeros(100)
    w[0] = 100.0
    assert effective_sample_size(w) == pytest.approx(1.0)
