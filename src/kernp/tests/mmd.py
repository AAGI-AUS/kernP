"""MMD two-sample test."""

from __future__ import annotations

import numpy as np

from .._types import KernelSpec, KernelTestResult
from .._utils import ensure_rng, validate_input
from ..kernels import kernel_matrix, resolve_bandwidth
from ..permutation import permutation_mmd
from ..statistics import mmd2_unbiased


def mmd_test(
    x: np.ndarray,
    y: np.ndarray,
    kernel: KernelSpec = KernelSpec(),
    n_permutations: int = 500,
    seed: int | np.random.Generator | None = None,
) -> KernelTestResult:
    """Test whether two samples come from the same distribution using MMD.

    Args:
        x: First sample, shape (n, d) or (n,).
        y: Second sample, shape (m, d) or (m,).
        kernel: Kernel specification. Default: RBF with median heuristic.
        n_permutations: Number of permutations. Default: 500.
        seed: Random seed for reproducibility.

    Returns:
        KernelTestResult with statistic, p_value, and null distribution.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(42)
        >>> x = rng.normal(size=(100, 2))
        >>> y = rng.normal(loc=1.0, size=(100, 2))
        >>> result = mmd_test(x, y, seed=1)
        >>> result.p_value < 0.05
        True
    """
    rng = ensure_rng(seed)
    x = validate_input(x, "x", min_n=5)
    y = validate_input(y, "y", min_n=5)
    nx, ny = x.shape[0], y.shape[0]

    if x.shape[1] != y.shape[1]:
        raise ValueError(
            f"`x` and `y` must have the same number of columns "
            f"({x.shape[1]} vs {y.shape[1]})."
        )

    pooled = np.vstack([x, y])
    kernel = resolve_bandwidth(kernel, pooled)

    K_pool = kernel_matrix(pooled, kernel=kernel)
    Kxx = K_pool[:nx, :nx]
    Kyy = K_pool[nx:, nx:]
    Kxy = K_pool[:nx, nx:]

    stat_obs = mmd2_unbiased(Kxx, Kyy, Kxy)
    null_dist = permutation_mmd(K_pool, nx, ny, n_permutations, rng)
    p_value = float(1 + np.sum(null_dist >= stat_obs)) / (1 + n_permutations)

    return KernelTestResult(
        statistic=stat_obs,
        p_value=p_value,
        method="MMD",
        n=nx + ny,
        n_permutations=n_permutations,
        null_distribution=null_dist,
        kernel_x=kernel,
    )
