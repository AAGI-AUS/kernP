"""Core data types for kernP."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np


@dataclass(frozen=True)
class KernelSpec:
    """Kernel specification.

    Args:
        type: Kernel type. One of "rbf", "matern", "linear", "polynomial".
        bandwidth: Lengthscale for RBF/Matern. "median" for automatic selection.
        nu: Smoothness for Matern kernel (0.5, 1.5, 2.5, or inf).
        degree: Degree for polynomial kernel.
        offset: Offset for polynomial kernel.

    Example:
        >>> k = KernelSpec()  # default RBF with median heuristic
        >>> k = KernelSpec("rbf", bandwidth=1.0)
        >>> k = KernelSpec("matern", nu=1.5)
        >>> k = KernelSpec("linear")
    """

    type: Literal["rbf", "matern", "linear", "polynomial"] = "rbf"
    bandwidth: float | str = "median"
    nu: float = 2.5
    degree: int = 2
    offset: float = 1.0

    def __post_init__(self) -> None:
        if self.type not in ("rbf", "matern", "linear", "polynomial"):
            raise ValueError(
                f"Unknown kernel type '{self.type}'. "
                "Must be 'rbf', 'matern', 'linear', or 'polynomial'."
            )
        if self.type in ("rbf", "matern") and isinstance(self.bandwidth, (int, float)):
            if self.bandwidth <= 0:
                raise ValueError("`bandwidth` must be positive.")
        if self.type == "matern" and self.nu <= 0:
            raise ValueError("`nu` must be positive.")


@dataclass
class KernelTestResult:
    """Result from a kernel-based hypothesis test.

    Attributes:
        statistic: The observed test statistic.
        p_value: Permutation p-value.
        method: Name of the test method.
        n: Sample size.
        n_permutations: Number of permutations used.
        null_distribution: Array of permuted test statistics.
        ess: Effective sample size (for weighted tests).
        weights: Estimated weights (for diagnostics).
        kernel_x: Kernel specification used for X.
        kernel_y: Kernel specification used for Y.
        hierarchical: Extra info for hierarchical tests.
    """

    statistic: float
    p_value: float
    method: str
    n: int
    n_permutations: int
    null_distribution: np.ndarray
    ess: float = float("nan")
    weights: Optional[np.ndarray] = None
    kernel_x: Optional[KernelSpec] = None
    kernel_y: Optional[KernelSpec] = None
    hierarchical: Optional[dict] = None

    def __repr__(self) -> str:
        parts = [
            f"\n  {self.method} Test\n",
            f"Statistic: {self.statistic:.6g}",
            f"P-value:   {self.p_value:.4f}",
            f"N:         {self.n}",
            f"Perms:     {self.n_permutations}",
        ]
        for label, k in [("Kernel X", self.kernel_x), ("Kernel Y", self.kernel_y)]:
            if k is not None:
                bw = ""
                if k.type in ("rbf", "matern") and isinstance(k.bandwidth, float):
                    bw = f" (bw = {k.bandwidth:.4g})"
                parts.append(f"{label}:  {k.type}{bw}")
        if not np.isnan(self.ess):
            parts.append(f"ESS:       {self.ess:.1f}")
        return "\n".join(parts) + "\n"

    def summary(self) -> str:
        """Detailed summary including null distribution statistics."""
        nd = self.null_distribution
        extra = (
            f"\nNull distribution:\n"
            f"  Min:    {nd.min():.4g}\n"
            f"  Median: {float(np.median(nd)):.4g}\n"
            f"  Max:    {nd.max():.4g}\n"
            f"  SD:     {nd.std():.4g}\n"
        )
        return repr(self) + extra

    def plot(self, ax=None):
        """Plot permutation null distribution with observed statistic.

        Args:
            ax: Optional matplotlib Axes. If None, creates a new figure.

        Returns:
            The matplotlib Axes object.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "matplotlib is required for plotting. "
                "Install with: pip install kernP[plot]"
            ) from None

        if ax is None:
            _, ax = plt.subplots()
        ax.hist(
            self.null_distribution,
            bins=30,
            density=True,
            color="grey",
            edgecolor="white",
            alpha=0.8,
        )
        ax.axvline(
            self.statistic,
            color="#D55E00",
            lw=2,
            ls="--",
            label=f"Observed = {self.statistic:.4g}",
        )
        ax.set_xlabel("Test Statistic")
        ax.set_title(f"{self.method} Permutation Null")
        ax.legend(
            [
                f"Observed = {self.statistic:.4g}",
                f"p = {self.p_value:.4f}",
            ]
        )
        return ax


@dataclass
class PropensityFit:
    """Result from propensity score estimation.

    Attributes:
        scores: Estimated propensity scores P(T=1|X).
        method: Estimation method used.
        trim: Trimming threshold applied.
        n_trimmed: Number of scores that were trimmed.
        n: Sample size.
    """

    scores: np.ndarray
    method: str
    trim: float
    n_trimmed: int
    n: int

    def __repr__(self) -> str:
        return (
            f"PropensityFit(method='{self.method}', n={self.n}, "
            f"trimmed={self.n_trimmed}, "
            f"range=[{self.scores.min():.3f}, {self.scores.max():.3f}])"
        )


@dataclass
class DensityRatioFit:
    """Result from density ratio estimation.

    Attributes:
        weights: Estimated importance weights.
        ratios: Raw density ratios before normalisation.
        ess: Effective sample size.
        method: Estimation method used.
        n: Sample size.
    """

    weights: np.ndarray
    ratios: np.ndarray
    ess: float
    method: str
    n: int

    def __repr__(self) -> str:
        return (
            f"DensityRatioFit(method='{self.method}', n={self.n}, "
            f"ess={self.ess:.1f}, "
            f"weight_range=[{self.weights.min():.3g}, {self.weights.max():.3g}])"
        )


@dataclass
class OverlapDiagnostic:
    """Propensity score overlap diagnostic.

    Attributes:
        treated: Summary statistics for treated group.
        control: Summary statistics for control group.
        overlap_fraction: Fraction of propensity score range that overlaps.
        overlap_warning: True if overlap is poor.
    """

    treated: dict
    control: dict
    overlap_fraction: float
    overlap_warning: bool

    def __repr__(self) -> str:
        status = "WARNING: Poor overlap" if self.overlap_warning else "OK"
        return (
            f"OverlapDiagnostic(overlap={self.overlap_fraction:.1%}, {status})"
        )
