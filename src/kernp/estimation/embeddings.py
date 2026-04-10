"""Conditional mean embedding estimation via kernel ridge regression."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._types import KernelSpec
from ..kernels import kernel_matrix, resolve_bandwidth


@dataclass
class _CMEFit:
    """Fitted conditional mean embedding."""
    W: np.ndarray
    Ky: np.ndarray
    x_train: np.ndarray
    kernel_x: KernelSpec
    kernel_y: KernelSpec
    lam: float

    def predict(self, x_new: np.ndarray) -> np.ndarray:
        """Predict embedding weights at new points.

        Args:
            x_new: New conditioning points, shape (m, d).

        Returns:
            Weight matrix of shape (m, n_train).
        """
        x_new = np.asarray(x_new, dtype=np.float64)
        if x_new.ndim == 1:
            x_new = x_new[:, np.newaxis]
        Kxs = kernel_matrix(x_new, self.x_train, kernel=self.kernel_x)
        return Kxs @ self.W


def fit_cme(
    x: np.ndarray,
    y: np.ndarray,
    kernel_x: KernelSpec = KernelSpec(),
    kernel_y: KernelSpec = KernelSpec(),
    lam: float | str = "cv",
) -> _CMEFit:
    """Fit conditional mean embedding mu(Y|X) via kernel ridge regression.

    Args:
        x: Conditioning variables, shape (n, dx).
        y: Target variables, shape (n, dy).
        kernel_x: Kernel for X.
        kernel_y: Kernel for Y.
        lam: Ridge parameter. "cv" for LOO cross-validation.

    Returns:
        _CMEFit object with predict() method.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    if y.ndim == 1:
        y = y[:, np.newaxis]
    n = x.shape[0]

    kernel_x = resolve_bandwidth(kernel_x, x)
    kernel_y = resolve_bandwidth(kernel_y, y)

    Kx = kernel_matrix(x, kernel=kernel_x)
    Ky = kernel_matrix(y, kernel=kernel_y)

    if lam == "cv":
        lam = _cv_ridge_lambda(Kx, Ky)

    reg = Kx + n * lam * np.eye(n)
    W = np.linalg.solve(reg, np.eye(n))

    return _CMEFit(
        W=W, Ky=Ky, x_train=x,
        kernel_x=kernel_x, kernel_y=kernel_y, lam=lam,
    )


def _cv_ridge_lambda(Kx: np.ndarray, Ky: np.ndarray) -> float:
    """LOO cross-validation for ridge parameter."""
    n = Kx.shape[0]
    lambdas = np.logspace(-6, 1, 15)
    errors = np.empty(len(lambdas))

    for i, lam in enumerate(lambdas):
        reg = Kx + n * lam * np.eye(n)
        H = Kx @ np.linalg.solve(reg, np.eye(n))
        resid = Ky - H @ Ky
        diag_h = np.maximum(1 - np.diag(H), 1e-10)
        errors[i] = np.mean((resid / diag_h[:, None]) ** 2)

    return float(lambdas[np.argmin(errors)])
