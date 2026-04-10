"""Propensity score estimation."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from .._types import PropensityFit
from .._utils import ensure_rng


def estimate_propensity(
    treatment: np.ndarray,
    covariates: np.ndarray,
    model: str = "logistic",
    cross_fit: bool = True,
    n_folds: int = 5,
    trim: float = 0.01,
    seed: int | np.random.Generator | None = None,
) -> PropensityFit:
    """Estimate propensity scores P(T=1|X).

    Args:
        treatment: Binary treatment vector (0/1), shape (n,).
        covariates: Confounders, shape (n, d).
        model: "logistic" (default), "random_forest", or "xgboost".
        cross_fit: If True, uses k-fold cross-fitting. Default: True.
        n_folds: Number of cross-fitting folds. Default: 5.
        trim: Trim extreme scores to [trim, 1-trim]. Default: 0.01.
        seed: Random seed.

    Returns:
        PropensityFit with estimated scores.
    """
    rng = ensure_rng(seed)
    treatment = np.asarray(treatment, dtype=int).ravel()
    covariates = np.asarray(covariates, dtype=np.float64)
    if covariates.ndim == 1:
        covariates = covariates[:, np.newaxis]
    n = len(treatment)

    if not np.all(np.isin(treatment, [0, 1])):
        raise ValueError("`treatment` must be binary (0/1).")

    estimator = _make_estimator(model, rng)

    if cross_fit and n >= n_folds * 5:
        scores = cross_val_predict(
            estimator, covariates, treatment, cv=n_folds, method="predict_proba"
        )[:, 1]
    else:
        estimator.fit(covariates, treatment)
        scores = estimator.predict_proba(covariates)[:, 1]

    n_trimmed = int(np.sum((scores < trim) | (scores > 1 - trim)))
    scores = np.clip(scores, trim, 1 - trim)

    return PropensityFit(
        scores=scores,
        method=model,
        trim=trim,
        n_trimmed=n_trimmed,
        n=n,
    )


def _make_estimator(model: str, rng: np.random.Generator):
    """Create a scikit-learn classifier."""
    seed_int = int(rng.integers(0, 2**31))

    if model == "logistic":
        return LogisticRegression(max_iter=1000, random_state=seed_int)
    elif model == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=500, random_state=seed_int
        )
    elif model == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError:
            raise ImportError(
                "xgboost required. Install with: pip install kernP[xgboost]"
            ) from None
        return XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            random_state=seed_int, verbosity=0,
        )
    else:
        raise ValueError(f"Unknown model: '{model}'")
