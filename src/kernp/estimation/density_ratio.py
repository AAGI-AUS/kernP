"""Density ratio estimation via NCE and RuLSIF."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .._types import DensityRatioFit
from .._utils import effective_sample_size, ensure_rng
from ..kernels import KernelSpec, kernel_matrix, resolve_bandwidth


def estimate_density_ratio(
    x: np.ndarray,
    z: np.ndarray,
    method: str = "logistic",
    n_noise: int = 1,
    seed: int | np.random.Generator | None = None,
) -> DensityRatioFit:
    """Estimate density ratios p*(x)/p(x|z) via Noise Contrastive Estimation.

    Args:
        x: Treatment variable, shape (n,) or (n, dx).
        z: Confounders, shape (n, dz).
        method: "logistic" (default), "random_forest", or "xgboost".
        n_noise: Number of noise samples per real sample. Default: 1.
        seed: Random seed.

    Returns:
        DensityRatioFit with weights, ratios, and ESS.
    """
    rng = ensure_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, np.newaxis]
    n = x.shape[0]

    if z.shape[0] != n:
        raise ValueError("`x` and `z` must have the same number of rows.")

    # Joint samples (label=1) and product-of-marginals (label=0)
    n_neg = n * n_noise
    x_perm = x[rng.choice(n, n_neg, replace=True)]
    z_rep = np.tile(z, (n_noise, 1))

    features_pos = np.hstack([x, z])
    features_neg = np.hstack([x_perm, z_rep])
    features = np.vstack([features_pos, features_neg])
    labels = np.concatenate([np.ones(n), np.zeros(n_neg)])

    # Train classifier
    from .propensity import _make_estimator
    estimator = _make_estimator(method, rng)
    estimator.fit(features, labels)
    probs = estimator.predict_proba(features)[:, 1]

    probs_joint = np.clip(probs[:n], 1e-6, 1 - 1e-6)
    ratios = (probs_joint / (1 - probs_joint)) * n_noise

    weights = ratios / ratios.sum() * n
    ess = effective_sample_size(weights)

    return DensityRatioFit(
        weights=weights,
        ratios=ratios,
        ess=ess,
        method=method,
        n=n,
    )


def estimate_rulsif(
    x_num: np.ndarray,
    x_den: np.ndarray,
    kernel: KernelSpec = KernelSpec(),
    lam: float = 0.1,
    alpha: float = 0.0,
) -> dict:
    """RuLSIF kernel-based density ratio estimation.

    Args:
        x_num: Numerator samples, shape (n_num, d).
        x_den: Denominator samples, shape (n_den, d).
        kernel: Kernel specification.
        lam: Regularisation parameter.
        alpha: Relative parameter (0=LSIF).

    Returns:
        Dict with 'weights', 'ess', 'method'.
    """
    x_num = np.asarray(x_num, dtype=np.float64)
    x_den = np.asarray(x_den, dtype=np.float64)
    if x_num.ndim == 1:
        x_num = x_num[:, np.newaxis]
    if x_den.ndim == 1:
        x_den = x_den[:, np.newaxis]

    n_num, n_den = x_num.shape[0], x_den.shape[0]
    kernel = resolve_bandwidth(kernel, np.vstack([x_num, x_den]))

    K_num_num = kernel_matrix(x_num, kernel=kernel)
    K_den_num = kernel_matrix(x_den, x_num, kernel=kernel)

    H = ((1 - alpha) / n_den * K_den_num.T @ K_den_num
         + alpha / n_num * K_num_num
         + lam * np.eye(n_num))
    h = K_num_num.mean(axis=0)

    theta = np.linalg.solve(H, h)
    theta = np.maximum(theta, 0.0)

    weights = np.maximum(K_den_num @ theta, 1e-8)
    weights = weights / weights.sum() * n_den
    ess = effective_sample_size(weights)

    return {"weights": weights, "ess": ess, "method": "rulsif"}
