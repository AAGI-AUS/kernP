"""Hierarchical kernel causal test for clustered data."""

from __future__ import annotations

import numpy as np

from .._types import KernelSpec, KernelTestResult
from .._utils import ensure_rng, validate_input
from ..kernels import kernel_matrix, resolve_bandwidth
from ..statistics import mmd2_unbiased
from .drdate import dr_date_test, _compute_dr_date_stat
from .drdett import dr_dett_test, _compute_dr_dett_stat
from .bdhsic import bd_hsic_test


def hierarchical_test(
    y: np.ndarray,
    treatment: np.ndarray,
    covariates: np.ndarray,
    cluster_id: np.ndarray,
    method: str = "dr-date",
    kernel_y: KernelSpec = KernelSpec(),
    n_permutations: int = 500,
    weight_method: str = "equal",
    seed: int | np.random.Generator | None = None,
    verbose: bool = False,
) -> KernelTestResult:
    """Kernel causal test for hierarchical/clustered data.

    Decomposes the test into within-cluster and between-cluster components
    with level-appropriate permutation.

    Args:
        y: Outcome, shape (n,) or (n, dy).
        treatment: Treatment variable.
        covariates: Confounders, shape (n, d).
        cluster_id: Cluster/group identifier for each observation.
        method: "dr-date", "dr-dett", or "bd-hsic".
        kernel_y: Kernel for outcome space.
        n_permutations: Number of permutations.
        weight_method: "equal", "icc", or "within_only".
        seed: Random seed.
        verbose: Print progress.

    Returns:
        KernelTestResult with hierarchical decomposition info.
    """
    rng = ensure_rng(seed)
    y = validate_input(y, "y")
    covariates = validate_input(covariates, "covariates")
    treatment = np.asarray(treatment).ravel()
    cluster_id = np.asarray(cluster_id).ravel()
    n = y.shape[0]

    clusters = np.unique(cluster_id)
    n_clust = len(clusters)
    if n_clust < 3:
        raise ValueError("At least 3 clusters are required.")

    kernel_y = resolve_bandwidth(kernel_y, y)
    Ky_full = kernel_matrix(y, kernel=kernel_y)

    # Within-cluster statistics
    within_stats = np.full(n_clust, np.nan)
    within_n = np.zeros(n_clust, dtype=int)

    for j, cl in enumerate(clusters):
        idx = np.where(cluster_id == cl)[0]
        within_n[j] = len(idx)
        if len(idx) < 10:
            continue
        try:
            if method == "bd-hsic":
                res = bd_hsic_test(treatment[idx], y[idx], covariates[idx],
                                   kernel_y=kernel_y, n_permutations=0, seed=rng)
            elif method == "dr-dett":
                res = dr_dett_test(y[idx], treatment[idx], covariates[idx],
                                   kernel_y=kernel_y, n_permutations=0, seed=rng)
            else:
                res = dr_date_test(y[idx], treatment[idx], covariates[idx],
                                   kernel_y=kernel_y, n_permutations=0, seed=rng)
            within_stats[j] = res.statistic
        except Exception:
            pass

    # Between-cluster kernel
    K_between = np.zeros((n_clust, n_clust))
    for j1 in range(n_clust):
        idx1 = np.where(cluster_id == clusters[j1])[0]
        for j2 in range(j1, n_clust):
            idx2 = np.where(cluster_id == clusters[j2])[0]
            K_between[j1, j2] = Ky_full[np.ix_(idx1, idx2)].mean()
            K_between[j2, j1] = K_between[j1, j2]

    cluster_t = np.array([
        int(treatment[cluster_id == cl].mean() > 0.5) for cl in clusters
    ])
    idx_t1 = np.where(cluster_t == 1)[0]
    idx_t0 = np.where(cluster_t == 0)[0]

    if len(idx_t1) >= 2 and len(idx_t0) >= 2:
        between_stat = mmd2_unbiased(
            K_between[np.ix_(idx_t1, idx_t1)],
            K_between[np.ix_(idx_t0, idx_t0)],
            K_between[np.ix_(idx_t1, idx_t0)],
        )
    else:
        between_stat = 0.0

    valid = ~np.isnan(within_stats)
    avg_within = (
        np.average(within_stats[valid], weights=within_n[valid])
        if valid.any() else 0.0
    )

    var_between = np.var([y[cluster_id == cl, 0].mean() for cl in clusters])
    var_total = np.var(y[:, 0]) + 1e-10
    icc = float(np.clip(var_between / var_total, 0, 1))

    combined = _combine(avg_within, between_stat, weight_method, icc)

    # Permutation: permute treatment within clusters
    null_dist = np.empty(n_permutations)
    for p in range(n_permutations):
        t_perm = treatment.copy()
        for cl in clusters:
            idx = np.where(cluster_id == cl)[0]
            if len(idx) > 1:
                t_perm[idx] = treatment[idx[rng.permutation(len(idx))]]

        p_within = np.full(n_clust, np.nan)
        for j, cl in enumerate(clusters):
            idx = np.where(cluster_id == cl)[0]
            if len(idx) < 10:
                continue
            try:
                if method == "bd-hsic":
                    res = bd_hsic_test(t_perm[idx], y[idx], covariates[idx],
                                       kernel_y=kernel_y, n_permutations=0, seed=rng)
                elif method == "dr-dett":
                    res = dr_dett_test(y[idx], t_perm[idx], covariates[idx],
                                       kernel_y=kernel_y, n_permutations=0, seed=rng)
                else:
                    res = dr_date_test(y[idx], t_perm[idx], covariates[idx],
                                       kernel_y=kernel_y, n_permutations=0, seed=rng)
                p_within[j] = res.statistic
            except Exception:
                pass

        pv = ~np.isnan(p_within)
        p_avg = np.average(p_within[pv], weights=within_n[pv]) if pv.any() else 0.0

        p_ct = np.array([int(t_perm[cluster_id == cl].mean() > 0.5) for cl in clusters])
        p_t1, p_t0 = np.where(p_ct == 1)[0], np.where(p_ct == 0)[0]
        if len(p_t1) >= 2 and len(p_t0) >= 2:
            p_between = mmd2_unbiased(
                K_between[np.ix_(p_t1, p_t1)],
                K_between[np.ix_(p_t0, p_t0)],
                K_between[np.ix_(p_t1, p_t0)],
            )
        else:
            p_between = 0.0

        null_dist[p] = _combine(p_avg, p_between, weight_method, icc)

    p_value = float(1 + np.sum(null_dist >= combined)) / (1 + n_permutations)

    return KernelTestResult(
        statistic=combined,
        p_value=p_value,
        method=f"Hierarchical-{method.upper().replace('-','')}",
        n=n,
        n_permutations=n_permutations,
        null_distribution=null_dist,
        kernel_y=kernel_y,
        hierarchical={
            "n_clusters": n_clust,
            "within_stats": within_stats,
            "between_stat": between_stat,
            "weight_method": weight_method,
        },
    )


def _combine(avg_within: float, between: float, method: str, icc: float) -> float:
    if method == "equal":
        return 0.5 * avg_within + 0.5 * between
    elif method == "icc":
        return icc * between + (1 - icc) * avg_within
    else:  # within_only
        return avg_within
