"""Kernel functions and matrix computation."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist, pdist

from ._types import KernelSpec


def select_bandwidth(x: np.ndarray, method: str = "median") -> float:
    """Select kernel bandwidth.

    Args:
        x: Data matrix of shape (n, d).
        method: "median" (default) or "scott".

    Returns:
        Positive bandwidth scalar.

    Example:
        >>> import numpy as np
        >>> x = np.random.default_rng(42).normal(size=(100, 2))
        >>> bw = select_bandwidth(x)
        >>> bw > 0
        True
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, np.newaxis]

    if method == "median":
        return _median_bandwidth(x)
    elif method == "scott":
        n, d = x.shape
        sd_pooled = np.sqrt(np.mean(np.var(x, axis=0)))
        return float(n ** (-1.0 / (d + 4)) * sd_pooled)
    else:
        raise ValueError(f"Unknown bandwidth method: '{method}'")


def _median_bandwidth(x: np.ndarray) -> float:
    """Median heuristic: sqrt(median of squared pairwise distances)."""
    n = x.shape[0]
    if n > 2500:
        idx = np.random.default_rng().choice(n, 2500, replace=False)
        x = x[idx]
    dists = pdist(x, metric="sqeuclidean")
    pos = dists[dists > 0]
    if len(pos) == 0:
        return 1.0
    return float(np.sqrt(np.median(pos)))


def resolve_bandwidth(kernel: KernelSpec, x: np.ndarray) -> KernelSpec:
    """Resolve 'median' bandwidth to a numeric value.

    Args:
        kernel: Kernel specification (possibly with bandwidth="median").
        x: Data matrix used for the median heuristic.

    Returns:
        New KernelSpec with numeric bandwidth.
    """
    if kernel.bandwidth != "median":
        return kernel
    bw = _median_bandwidth(np.asarray(x, dtype=np.float64).reshape(-1, 1)
                           if np.asarray(x).ndim == 1
                           else np.asarray(x, dtype=np.float64))
    return KernelSpec(
        type=kernel.type,
        bandwidth=bw,
        nu=kernel.nu,
        degree=kernel.degree,
        offset=kernel.offset,
    )


def kernel_matrix(
    x: np.ndarray,
    y: np.ndarray | None = None,
    kernel: KernelSpec = KernelSpec(),
) -> np.ndarray:
    """Compute the kernel (Gram) matrix.

    Args:
        x: First data matrix of shape (n, d) or (n,).
        y: Second data matrix of shape (m, d). If None, computes K(x, x).
        kernel: Kernel specification.

    Returns:
        Kernel matrix of shape (n, m).

    Example:
        >>> import numpy as np
        >>> x = np.random.default_rng(42).normal(size=(50, 2))
        >>> K = kernel_matrix(x)
        >>> K.shape
        (50, 50)
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    if y is None:
        y = x
    else:
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, np.newaxis]

    if x.shape[1] != y.shape[1]:
        raise ValueError(
            f"`x` and `y` must have the same number of columns "
            f"({x.shape[1]} vs {y.shape[1]})."
        )

    # Resolve bandwidth
    if kernel.type in ("rbf", "matern") and kernel.bandwidth == "median":
        pooled = x if x is y else np.vstack([x, y])
        kernel = resolve_bandwidth(kernel, pooled)

    if kernel.type == "rbf":
        return _rbf_kernel(x, y, float(kernel.bandwidth))
    elif kernel.type == "matern":
        return _matern_kernel(x, y, float(kernel.bandwidth), kernel.nu)
    elif kernel.type == "linear":
        return x @ y.T
    elif kernel.type == "polynomial":
        return (x @ y.T + kernel.offset) ** kernel.degree
    else:
        raise ValueError(f"Unknown kernel type: '{kernel.type}'")


def _rbf_kernel(x: np.ndarray, y: np.ndarray, bandwidth: float) -> np.ndarray:
    """RBF kernel: K(x,y) = exp(-||x-y||^2 / (2 * bw^2))."""
    dist2 = cdist(x, y, metric="sqeuclidean")
    return np.exp(-dist2 / (2.0 * bandwidth * bandwidth))


def _matern_kernel(
    x: np.ndarray, y: np.ndarray, bandwidth: float, nu: float
) -> np.ndarray:
    """Matern kernel for nu = 0.5, 1.5, 2.5, or inf (RBF)."""
    dist = cdist(x, y, metric="euclidean")
    l = bandwidth  # noqa: E741

    if nu == 0.5:
        return np.exp(-dist / l)
    elif abs(nu - 1.5) < 1e-10:
        s3 = np.sqrt(3.0) * dist / l
        return (1.0 + s3) * np.exp(-s3)
    elif abs(nu - 2.5) < 1e-10:
        s5 = np.sqrt(5.0) * dist / l
        dist2 = cdist(x, y, metric="sqeuclidean")
        return (1.0 + s5 + (5.0 / 3.0) * dist2 / (l * l)) * np.exp(-s5)
    else:
        # Fall back to RBF for nu=inf or unsupported
        return _rbf_kernel(x, y, bandwidth)
