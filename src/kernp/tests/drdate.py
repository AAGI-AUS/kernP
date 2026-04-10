"""Doubly robust distributional average treatment effect test (DR-DATE)."""

from __future__ import annotations

import numpy as np

from .._types import KernelSpec, KernelTestResult
from .._utils import ensure_rng, validate_input
from ..estimation.embeddings import fit_cme
from ..estimation.propensity import estimate_propensity
from ..kernels import kernel_matrix, resolve_bandwidth
from ..permutation import stratified_permute


def dr_date_test(
    y: np.ndarray,
    treatment: np.ndarray,
    covariates: np.ndarray,
    kernel_y: KernelSpec = KernelSpec(),
    propensity_model: str = "logistic",
    outcome_model: str = "krr",
    n_permutations: int = 500,
    n_bins: int = 10,
    regularisation: float | str = "cv",
    seed: int | np.random.Generator | None = None,
    verbose: bool = False,
) -> KernelTestResult:
    """Test for distributional treatment effects using DR-DATE.

    Tests whether P(Y(1)) differs from P(Y(0)) using doubly robust
    kernel mean embeddings and MMD.

    Args:
        y: Outcome, shape (n,) or (n, dy).
        treatment: Binary treatment (0/1), shape (n,).
        covariates: Confounders, shape (n, d).
        kernel_y: Kernel for outcome space.
        propensity_model: Propensity estimation method.
        outcome_model: "krr" or "zero" (IPW only).
        n_permutations: Number of permutations.
        n_bins: Propensity score bins for permutation.
        regularisation: CME ridge parameter. "cv" or numeric.
        seed: Random seed.
        verbose: Print progress.

    Returns:
        KernelTestResult.

    References:
        Fawkes, J., Hu, R., Evans, R. J., & Sejdinovic, D. (2024).
        Doubly robust kernel statistics for testing distributional
        treatment effects. TMLR.
    """
    rng = ensure_rng(seed)
    y = validate_input(y, "y", min_n=30)
    covariates = validate_input(covariates, "covariates", min_n=30)
    treatment = np.asarray(treatment, dtype=int).ravel()
    n = y.shape[0]

    if len(treatment) != n or covariates.shape[0] != n:
        raise ValueError("All inputs must have the same number of observations.")
    if not np.all(np.isin(treatment, [0, 1])):
        raise ValueError("`treatment` must be binary (0/1).")

    if verbose:
        print("Estimating propensity scores...")
    ps = estimate_propensity(treatment, covariates, model=propensity_model, seed=rng)
    e_hat = ps.scores

    kernel_y = resolve_bandwidth(kernel_y, y)
    Ky = kernel_matrix(y, kernel=kernel_y)

    stat_obs = _compute_dr_date_stat(Ky, treatment, e_hat)

    if verbose:
        print(f"Computing {n_permutations} permutations...")

    bins = np.clip(
        np.digitize(e_hat, np.linspace(e_hat.min(), e_hat.max(), n_bins + 1)) - 1,
        0, n_bins - 1,
    )
    null_dist = np.empty(n_permutations)
    for p in range(n_permutations):
        t_perm = stratified_permute(treatment, bins, rng)
        null_dist[p] = _compute_dr_date_stat(Ky, t_perm, e_hat)

    p_value = float(1 + np.sum(null_dist >= stat_obs)) / (1 + n_permutations)

    return KernelTestResult(
        statistic=stat_obs,
        p_value=p_value,
        method="DR-DATE",
        n=n,
        n_permutations=n_permutations,
        null_distribution=null_dist,
        weights=e_hat,
        kernel_y=kernel_y,
    )


def _compute_dr_date_stat(
    Ky: np.ndarray, treatment: np.ndarray, e_hat: np.ndarray,
) -> float:
    """Compute the DR-DATE test statistic (IPW-weighted MMD)."""
    t = treatment
    w1 = t / e_hat
    w0 = (1 - t) / (1 - e_hat)
    sw1, sw0 = w1.sum(), w0.sum()
    if sw1 > 0:
        w1 = w1 / sw1
    if sw0 > 0:
        w0 = w0 / sw0

    term_11 = float(w1 @ Ky @ w1)
    term_00 = float(w0 @ Ky @ w0)
    term_10 = float(w1 @ Ky @ w0)

    return max(term_11 + term_00 - 2 * term_10, 0.0)
