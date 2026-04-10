"""Backdoor-HSIC test for causal association."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from .._types import KernelSpec, KernelTestResult
from .._utils import effective_sample_size, ensure_rng, validate_input
from ..estimation.density_ratio import estimate_density_ratio, estimate_rulsif
from ..kernels import kernel_matrix, resolve_bandwidth
from ..permutation import cluster_permutation_hsic
from ..statistics import weighted_hsic_stat


def bd_hsic_test(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    kernel_x: KernelSpec = KernelSpec(),
    kernel_y: KernelSpec = KernelSpec(),
    density_ratio: str = "logistic",
    n_permutations: int = 500,
    n_clusters: int | str = "auto",
    split_ratio: float = 0.5,
    seed: int | np.random.Generator | None = None,
    verbose: bool = False,
) -> KernelTestResult:
    """Test causal association via backdoor-adjusted HSIC.

    Tests H_0: p(y | do(x)) = p*(y) using importance-weighted HSIC.

    Args:
        x: Treatment variable, shape (n,) or (n, dx).
        y: Outcome variable, shape (n,) or (n, dy).
        z: Confounders, shape (n, dz).
        kernel_x: Kernel for treatment space.
        kernel_y: Kernel for outcome space.
        density_ratio: Method for density ratio estimation.
        n_permutations: Number of permutations. Default: 500.
        n_clusters: Clusters for valid permutation. "auto" or int.
        split_ratio: Train/test split ratio. Default: 0.5.
        seed: Random seed.
        verbose: Print progress messages.

    Returns:
        KernelTestResult.

    References:
        Hu, R., Sejdinovic, D., & Evans, R. J. (2024). A kernel test
        for causal association via noise contrastive backdoor adjustment.
        JMLR, 25(160), 1-56.
    """
    rng = ensure_rng(seed)
    x = validate_input(x, "x", min_n=20)
    y = validate_input(y, "y", min_n=20)
    z = validate_input(z, "z", min_n=20)
    n = x.shape[0]

    if y.shape[0] != n or z.shape[0] != n:
        raise ValueError("All inputs must have the same number of observations.")

    # Split data
    n_train = int(n * split_ratio)
    idx = rng.permutation(n)
    idx_train, idx_test = idx[:n_train], idx[n_train:]
    n_test = len(idx_test)

    if verbose:
        print(f"Training density ratio on {n_train} obs...")

    # Estimate density ratios on test set
    if density_ratio == "rulsif":
        dr = estimate_rulsif(x[idx_train], x[idx_test], kernel=kernel_x)
        weights = dr["weights"]
    else:
        dr = estimate_density_ratio(
            x[idx_test], z[idx_test], method=density_ratio, seed=rng,
        )
        weights = dr.weights

    ess = effective_sample_size(weights)
    if verbose:
        print(f"ESS: {ess:.1f} / {n_test}")

    # Kernel matrices on test data
    kernel_x = resolve_bandwidth(kernel_x, x[idx_test])
    kernel_y = resolve_bandwidth(kernel_y, y[idx_test])
    Kx = kernel_matrix(x[idx_test], kernel=kernel_x)
    Ky = kernel_matrix(y[idx_test], kernel=kernel_y)

    stat_obs = weighted_hsic_stat(Kx, Ky, weights)

    if verbose:
        print(f"Computing {n_permutations} permutations...")

    # Cluster for valid permutation
    features = np.column_stack([
        (weights - weights.mean()) / (weights.std() + 1e-10),
        (z[idx_test] - z[idx_test].mean(0)) / (z[idx_test].std(0) + 1e-10),
    ])
    k = _select_n_clusters(features, n_clusters)
    clusters = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(2**31))).fit_predict(features)

    null_dist = cluster_permutation_hsic(Kx, Ky, weights, clusters, n_permutations, rng)
    p_value = float(1 + np.sum(null_dist >= stat_obs)) / (1 + n_permutations)

    return KernelTestResult(
        statistic=stat_obs,
        p_value=p_value,
        method="bd-HSIC",
        n=n_test,
        n_permutations=n_permutations,
        null_distribution=null_dist,
        ess=ess,
        weights=weights,
        kernel_x=kernel_x,
        kernel_y=kernel_y,
    )


def _select_n_clusters(features: np.ndarray, n_clusters: int | str) -> int:
    if isinstance(n_clusters, int):
        return n_clusters
    max_k = min(10, features.shape[0] // 5)
    max_k = max(max_k, 2)
    best_k, best_inertia = 2, np.inf
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=5, max_iter=50, random_state=0)
        km.fit(features)
        if km.inertia_ < best_inertia:
            best_inertia = km.inertia_
            best_k = k
    return best_k
