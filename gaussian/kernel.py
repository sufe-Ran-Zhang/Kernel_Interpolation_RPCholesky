from __future__ import annotations
from dataclasses import dataclass
from typing import ClassVar
import math
import numpy as np
from numba import njit
from scipy.special import gamma, kv
from interpolation import Kernel, as_points, pairwise_sq_dists

@njit
def gaussian(x, y, ell):
    d2 = 0.
    for j in range(len(x)):
        d2 += (x[j]-y[j])**2
    return math.exp(-d2/(2*ell**2))

@dataclass(frozen=True)
class GaussianKernel(Kernel):
    """Gaussian / squared exponential kernel."""

    length_scale: float = 1.0
    variance: float = 1.0

    name: ClassVar[str] = "gaussian"
    is_stationary: ClassVar[bool] = True
    is_constant_diagonal: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if not np.isfinite(self.length_scale) or self.length_scale <= 0:
            raise ValueError("length_scale must be finite and positive")
        if not np.isfinite(self.variance) or self.variance <= 0:
            raise ValueError("variance must be finite and positive")

    def __call__(self, X: object, Y: object) -> np.ndarray:
        X_arr = as_points(X, name="X")
        Y_arr = as_points(Y, name="Y")
        d2 = pairwise_sq_dists(X_arr, Y_arr)
        return self.variance * np.exp(-0.5 * d2 / (self.length_scale**2))

    def diag(self, X: object) -> np.ndarray:
        X_arr = as_points(X, name="X")
        return np.full(X_arr.shape[0], self.variance, dtype=float)
