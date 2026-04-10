"""Internal utilities."""

from __future__ import annotations

import numpy as np


def validate_input(
    x: np.ndarray,
    name: str = "x",
    min_n: int = 1,
    min_d: int = 1,
) -> np.ndarray:
    """Validate and coerce input to a 2D float64 array.

    Args:
        x: Input data.
        name: Name for error messages.
        min_n: Minimum number of rows.
        min_d: Minimum number of columns.

    Returns:
        Validated 2D float64 array.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    if x.ndim != 2:
        raise ValueError(f"`{name}` must be 1D or 2D, got {x.ndim}D.")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"`{name}` contains non-finite values (NaN/Inf).")
    if x.shape[0] < min_n:
        raise ValueError(
            f"`{name}` must have at least {min_n} observations, got {x.shape[0]}."
        )
    if x.shape[1] < min_d:
        raise ValueError(
            f"`{name}` must have at least {min_d} columns, got {x.shape[1]}."
        )
    return x


def effective_sample_size(w: np.ndarray) -> float:
    """Compute effective sample size from importance weights.

    ESS = (sum(w))^2 / sum(w^2).

    Args:
        w: Non-negative weight vector.

    Returns:
        Effective sample size.

    Example:
        >>> import numpy as np
        >>> effective_sample_size(np.ones(100))
        100.0
    """
    w = np.asarray(w, dtype=np.float64)
    if np.any(w < 0):
        raise ValueError("Weights must be non-negative.")
    sw = w.sum()
    if sw == 0:
        return 0.0
    return float(sw * sw / np.sum(w * w))


def ensure_rng(seed: int | np.random.Generator | None = None) -> np.random.Generator:
    """Create or pass through a NumPy random generator.

    Args:
        seed: Integer seed, existing Generator, or None.

    Returns:
        A numpy random Generator.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)
