"""Kernel test statistics: HSIC, MMD, weighted HSIC."""

from __future__ import annotations

import numpy as np


def hsic_stat(Kx: np.ndarray, Ky: np.ndarray) -> float:
    """Biased HSIC estimator via centred kernel matrices.

    Args:
        Kx: Kernel matrix for X, shape (n, n).
        Ky: Kernel matrix for Y, shape (n, n).

    Returns:
        Scalar HSIC value.
    """
    n = Kx.shape[0]
    # Centre kernel matrices
    Kx_rm = Kx.mean(axis=1)
    Ky_rm = Ky.mean(axis=1)
    Kx_m = Kx.mean()
    Ky_m = Ky.mean()

    Kxc = Kx - Kx_rm[:, None] - Kx_rm[None, :] + Kx_m
    Kyc = Ky - Ky_rm[:, None] - Ky_rm[None, :] + Ky_m

    return float(np.sum(Kxc * Kyc)) / (n * n)


def weighted_hsic_stat(
    Kx: np.ndarray, Ky: np.ndarray, w: np.ndarray
) -> float:
    """Weighted HSIC statistic for bd-HSIC.

    Args:
        Kx: Kernel matrix for X, shape (n, n).
        Ky: Kernel matrix for Y, shape (n, n).
        w: Weight vector of length n.

    Returns:
        Scalar weighted HSIC value.
    """
    W = w.sum()
    wKx_row = (Kx @ w) / W
    wKy_row = (Ky @ w) / W
    wKx_mean = float(w @ Kx @ w) / (W * W)
    wKy_mean = float(w @ Ky @ w) / (W * W)

    Kxc = Kx - wKx_row[:, None] - wKx_row[None, :] + wKx_mean
    Kyc = Ky - wKy_row[:, None] - wKy_row[None, :] + wKy_mean

    ww = np.outer(w, w)
    return float(np.sum(ww * Kxc * Kyc)) / (W * W)


def mmd2_unbiased(
    Kxx: np.ndarray, Kyy: np.ndarray, Kxy: np.ndarray
) -> float:
    """Unbiased MMD^2 estimator.

    Args:
        Kxx: Kernel matrix for sample X, shape (n, n).
        Kyy: Kernel matrix for sample Y, shape (m, m).
        Kxy: Cross-kernel matrix, shape (n, m).

    Returns:
        Scalar unbiased MMD^2 value.
    """
    n = Kxx.shape[0]
    m = Kyy.shape[0]

    sum_xx = Kxx.sum() - np.trace(Kxx)
    sum_yy = Kyy.sum() - np.trace(Kyy)
    sum_xy = Kxy.sum()

    return float(
        sum_xx / (n * (n - 1))
        + sum_yy / (m * (m - 1))
        - 2.0 * sum_xy / (n * m)
    )


def mmd2_biased(
    Kxx: np.ndarray, Kyy: np.ndarray, Kxy: np.ndarray
) -> float:
    """Biased MMD^2 estimator.

    Args:
        Kxx: Kernel matrix for sample X, shape (n, n).
        Kyy: Kernel matrix for sample Y, shape (m, m).
        Kxy: Cross-kernel matrix, shape (n, m).

    Returns:
        Scalar biased MMD^2 value.
    """
    n = Kxx.shape[0]
    m = Kyy.shape[0]
    return float(
        Kxx.sum() / (n * n)
        + Kyy.sum() / (m * m)
        - 2.0 * Kxy.sum() / (n * m)
    )
