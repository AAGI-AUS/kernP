"""Overlap diagnostics and weight visualisation."""

from __future__ import annotations

import numpy as np

from ._types import OverlapDiagnostic, PropensityFit
from ._utils import effective_sample_size


def assess_overlap(
    propensity: np.ndarray | PropensityFit,
    treatment: np.ndarray,
) -> OverlapDiagnostic:
    """Diagnose propensity score overlap between treated and control.

    Args:
        propensity: Propensity scores or PropensityFit object.
        treatment: Binary treatment vector.

    Returns:
        OverlapDiagnostic with summary statistics.
    """
    if isinstance(propensity, PropensityFit):
        scores = propensity.scores
    else:
        scores = np.asarray(propensity, dtype=np.float64)
    treatment = np.asarray(treatment, dtype=int).ravel()

    s1 = scores[treatment == 1]
    s0 = scores[treatment == 0]

    def _summary(s):
        return {
            "min": float(s.min()),
            "q25": float(np.percentile(s, 25)),
            "median": float(np.median(s)),
            "q75": float(np.percentile(s, 75)),
            "max": float(s.max()),
        }

    overlap_min = max(s1.min(), s0.min())
    overlap_max = min(s1.max(), s0.max())
    full_range = max(s1.max(), s0.max()) - min(s1.min(), s0.min()) + 1e-10
    overlap_frac = max(0.0, overlap_max - overlap_min) / full_range

    return OverlapDiagnostic(
        treated=_summary(s1),
        control=_summary(s0),
        overlap_fraction=overlap_frac,
        overlap_warning=overlap_frac < 0.5,
    )


def plot_weights(weights: np.ndarray, ax=None, title: str = "Weight Distribution"):
    """Plot importance weight distribution with ESS annotation.

    Args:
        weights: Importance weights.
        ax: Optional matplotlib Axes.
        title: Plot title.

    Returns:
        The matplotlib Axes object.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "matplotlib required. Install with: pip install kernP[plot]"
        ) from None

    weights = np.asarray(weights)
    ess = effective_sample_size(weights)
    n = len(weights)

    if ax is None:
        _, ax = plt.subplots()
    ax.hist(weights, bins=30, density=True, color="grey", edgecolor="white", alpha=0.8)
    ax.axvline(1.0, color="#0072B2", lw=2, ls="--")
    ax.set_xlabel("Weight")
    ax.set_title(title)
    ax.legend([
        f"ESS = {ess:.1f} / {n}",
        f"ESS ratio = {ess / n * 100:.1f}%",
    ])
    return ax
