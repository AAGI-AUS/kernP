"""Shared test fixtures and configuration."""

import numpy as np
import pytest


@pytest.fixture
def rng():
    """Reproducible random number generator."""
    return np.random.default_rng(42)


@pytest.fixture
def sample_2d(rng):
    """100 x 2 standard normal sample."""
    return rng.normal(size=(100, 2))


@pytest.fixture
def dependent_xy(rng):
    """Dependent X and Y (linear + noise)."""
    n = 200
    x = rng.normal(size=n)
    y = x + rng.normal(size=n, scale=0.5)
    return x, y


@pytest.fixture
def independent_xy(rng):
    """Independent X and Y."""
    n = 200
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    return x, y


@pytest.fixture
def causal_data(rng):
    """Simulated causal data with confounders."""
    n = 300
    z = rng.normal(size=(n, 2))
    x = 0.5 * z[:, 0] + rng.normal(size=n)
    y = 0.8 * x + 0.5 * z[:, 1] + rng.normal(size=n, scale=0.5)
    return x, y, z


@pytest.fixture
def treatment_data(rng):
    """Simulated treatment data for DR tests."""
    n = 300
    covariates = rng.normal(size=(n, 2))
    logit_p = 0.5 * covariates[:, 0]
    treatment = rng.binomial(1, 1 / (1 + np.exp(-logit_p)))
    y = treatment * 1.0 + 0.5 * covariates[:, 0] + rng.normal(size=n, scale=0.5)
    return y, treatment, covariates
