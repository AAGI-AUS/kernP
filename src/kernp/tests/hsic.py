"""HSIC independence test."""

from __future__ import annotations

import numpy as np

from .._types import KernelSpec, KernelTestResult
from .._utils import ensure_rng, validate_input
from ..kernels import kernel_matrix, resolve_bandwidth
from ..permutation import permutation_hsic
from ..statistics import hsic_stat


def hsic_test(
    x: np.ndarray,
    y: np.ndarray,
    kernel_x: KernelSpec = KernelSpec(),
    kernel_y: KernelSpec = KernelSpec(),
    n_permutations: int = 500,
    seed: int | np.random.Generator | None = None,
) -> KernelTestResult:
    """Test independence between X and Y using HSIC.

    Uses the Hilbert-Schmidt Independence Criterion with permutation
    inference. Detects non-linear dependencies that correlation misses.

    Args:
        x: First variable, shape (n,) or (n, d1).
        y: Second variable, shape (n,) or (n, d2).
        kernel_x: Kernel for X. Default: RBF with median heuristic.
        kernel_y: Kernel for Y. Default: RBF with median heuristic.
        n_permutations: Number of permutations. Default: 500.
        seed: Random seed for reproducibility.

    Returns:
        KernelTestResult with statistic, p_value, and null distribution.

    Raises:
        ValueError: If x and y have different numbers of observations.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.normal(size=200)
        >>> y = x**2 + rng.normal(size=200, scale=0.3)
        >>> result = hsic_test(x, y, seed=1)
        >>> result.p_value < 0.05
        True
    """
    rng = ensure_rng(seed)
    x = validate_input(x, "x", min_n=10)
    y = validate_input(y, "y", min_n=10)
    n = x.shape[0]

    if y.shape[0] != n:
        raise ValueError(
            f"`x` and `y` must have the same number of observations "
            f"({n} vs {y.shape[0]})."
        )

    kernel_x = resolve_bandwidth(kernel_x, x)
    kernel_y = resolve_bandwidth(kernel_y, y)

    Kx = kernel_matrix(x, kernel=kernel_x)
    Ky = kernel_matrix(y, kernel=kernel_y)

    stat_obs = hsic_stat(Kx, Ky)
    null_dist = permutation_hsic(Kx, Ky, n_permutations, rng)
    p_value = float(1 + np.sum(null_dist >= stat_obs)) / (1 + n_permutations)

    return KernelTestResult(
        statistic=stat_obs,
        p_value=p_value,
        method="HSIC",
        n=n,
        n_permutations=n_permutations,
        null_distribution=null_dist,
        kernel_x=kernel_x,
        kernel_y=kernel_y,
    )
