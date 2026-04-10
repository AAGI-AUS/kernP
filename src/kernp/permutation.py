"""Permutation engines for kernel tests."""

from __future__ import annotations

import numpy as np

from .statistics import hsic_stat, mmd2_unbiased, weighted_hsic_stat


def permutation_hsic(
    Kx: np.ndarray,
    Ky: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute HSIC under n_perm permutations of Ky.

    Args:
        Kx: Kernel matrix for X, shape (n, n).
        Ky: Kernel matrix for Y, shape (n, n).
        n_perm: Number of permutations.
        rng: NumPy random generator.

    Returns:
        Array of n_perm HSIC values under permutation.
    """
    n = Kx.shape[0]
    results = np.empty(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(n)
        Ky_perm = Ky[np.ix_(perm, perm)]
        results[p] = hsic_stat(Kx, Ky_perm)
    return results


def permutation_mmd(
    K_pool: np.ndarray,
    n: int,
    m: int,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute MMD^2 under n_perm permutations of pooled data.

    Args:
        K_pool: (n+m) x (n+m) kernel matrix.
        n: Size of first sample.
        m: Size of second sample.
        n_perm: Number of permutations.
        rng: NumPy random generator.

    Returns:
        Array of n_perm MMD^2 values under permutation.
    """
    N = n + m
    results = np.empty(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(N)
        idx_x = perm[:n]
        idx_y = perm[n:]
        Kxx = K_pool[np.ix_(idx_x, idx_x)]
        Kyy = K_pool[np.ix_(idx_y, idx_y)]
        Kxy = K_pool[np.ix_(idx_x, idx_y)]
        results[p] = mmd2_unbiased(Kxx, Kyy, Kxy)
    return results


def cluster_permutation_hsic(
    Kx: np.ndarray,
    Ky: np.ndarray,
    weights: np.ndarray,
    clusters: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Cluster-based permutation for weighted HSIC (bd-HSIC).

    Permutes Y indices within clusters of similar conditional densities.

    Args:
        Kx: Kernel matrix for X.
        Ky: Kernel matrix for Y.
        weights: Density ratio weights.
        clusters: Integer cluster assignments.
        n_perm: Number of permutations.
        rng: NumPy random generator.

    Returns:
        Array of permuted weighted HSIC statistics.
    """
    n = Kx.shape[0]
    unique_clusters = np.unique(clusters)
    results = np.empty(n_perm)

    for p in range(n_perm):
        perm = np.arange(n)
        for k in unique_clusters:
            idx = np.where(clusters == k)[0]
            if len(idx) > 1:
                perm[idx] = idx[rng.permutation(len(idx))]
        Ky_perm = Ky[np.ix_(perm, perm)]
        results[p] = weighted_hsic_stat(Kx, Ky_perm, weights)

    return results


def stratified_permute(
    labels: np.ndarray,
    bins: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute labels within strata (bins).

    Args:
        labels: Array to permute (e.g., treatment indicators).
        bins: Integer bin assignments.
        rng: NumPy random generator.

    Returns:
        Permuted labels array.
    """
    result = labels.copy()
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        if len(idx) > 1:
            result[idx] = labels[idx[rng.permutation(len(idx))]]
    return result
