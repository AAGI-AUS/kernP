"""kernP: Kernel-based causal distributional testing.

Implements backdoor-adjusted HSIC (bd-HSIC) for testing causal
association, and doubly robust kernel statistics (DR-DATE, DR-DETT)
for testing distributional treatment effects beyond mean shifts.
"""

from ._types import (
    DensityRatioFit,
    KernelSpec,
    KernelTestResult,
    OverlapDiagnostic,
    PropensityFit,
)
from ._utils import effective_sample_size
from .diagnostics import assess_overlap, plot_weights
from .estimation import estimate_density_ratio, estimate_propensity
from .kernels import kernel_matrix, select_bandwidth
from .tests import (
    bd_hsic_test,
    dr_date_test,
    dr_dett_test,
    hierarchical_test,
    hsic_test,
    kernel_causal_test,
    mmd_test,
)

__all__ = [
    # Types
    "KernelSpec",
    "KernelTestResult",
    "PropensityFit",
    "DensityRatioFit",
    "OverlapDiagnostic",
    # Kernels
    "kernel_matrix",
    "select_bandwidth",
    # Base tests
    "hsic_test",
    "mmd_test",
    # Causal tests
    "bd_hsic_test",
    "dr_date_test",
    "dr_dett_test",
    "hierarchical_test",
    "kernel_causal_test",
    # Estimation
    "estimate_propensity",
    "estimate_density_ratio",
    # Diagnostics
    "assess_overlap",
    "plot_weights",
    "effective_sample_size",
]

__version__ = "0.1.0"
