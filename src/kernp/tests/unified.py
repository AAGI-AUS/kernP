"""Unified kernel causal test interface."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._types import KernelTestResult
from .bdhsic import bd_hsic_test
from .drdate import dr_date_test
from .drdett import dr_dett_test


def kernel_causal_test(
    data: Any = None,
    y: np.ndarray | str = None,
    treatment: np.ndarray | str = None,
    covariates: np.ndarray | list[str] | None = None,
    method: str = "dr-date",
    **kwargs: Any,
) -> KernelTestResult:
    """Unified interface for kernel causal tests.

    Accepts either arrays directly or a DataFrame with column names.

    Args:
        data: Optional DataFrame. If provided, y/treatment/covariates
            should be column name(s).
        y: Outcome array or column name.
        treatment: Treatment array or column name.
        covariates: Covariates array, or list of column names.
        method: "dr-date" (default), "dr-dett", or "bd-hsic".
        **kwargs: Passed to the underlying test function.

    Returns:
        KernelTestResult.

    Example:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from kernp import kernel_causal_test
        >>> rng = np.random.default_rng(42)
        >>> df = pd.DataFrame({
        ...     "y": rng.normal(size=200),
        ...     "t": rng.binomial(1, 0.5, size=200),
        ...     "x1": rng.normal(size=200),
        ... })
        >>> df["y"] += 0.5 * df["t"] + 0.3 * df["x1"]
        >>> result = kernel_causal_test(
        ...     df, y="y", treatment="t", covariates=["x1"],
        ...     method="dr-date", n_permutations=100, seed=1,
        ... )
    """
    if data is not None:
        y_arr, t_arr, cov_arr = _extract_from_dataframe(data, y, treatment, covariates)
    else:
        y_arr = np.asarray(y)
        t_arr = np.asarray(treatment)
        cov_arr = np.asarray(covariates) if covariates is not None else None

    if method == "dr-date":
        return dr_date_test(y_arr, t_arr, cov_arr, **kwargs)
    elif method == "dr-dett":
        return dr_dett_test(y_arr, t_arr, cov_arr, **kwargs)
    elif method == "bd-hsic":
        return bd_hsic_test(t_arr, y_arr, cov_arr, **kwargs)
    else:
        raise ValueError(f"Unknown method: '{method}'")


def _extract_from_dataframe(data, y, treatment, covariates):
    """Extract arrays from a DataFrame."""
    import pandas as pd
    if not isinstance(data, pd.DataFrame):
        raise TypeError("`data` must be a pandas DataFrame.")
    y_arr = data[y].values
    t_arr = data[treatment].values
    if isinstance(covariates, list):
        cov_arr = data[covariates].values
    else:
        cov_arr = data[covariates].values
    return y_arr, t_arr, cov_arr
