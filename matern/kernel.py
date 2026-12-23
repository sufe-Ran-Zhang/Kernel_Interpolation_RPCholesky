from __future__ import annotations
from dataclasses import dataclass
from typing import ClassVar
import math
import numpy as np
from numba import njit
from scipy.special import gamma, kv
from interpolation import Kernel, as_points, pairwise_sq_dists

@njit
def matern52(x, y, ell):
    d2 = 0.
    for j in range(len(x)):
        d2 += (x[j]-y[j])**2
    z = math.sqrt(5.)*math.sqrt(d2)/ell
    return (1.+z+z*z/3.)*math.exp(-z)

@dataclass(frozen=True)
class MaternKernel(Kernel):
    """Matern kernel for arbitrary positive smoothness ``nu``.

    Closed forms are used for half-integer ``nu`` up to ``9/2``
    (``0.5``, ``1.5``, ``2.5``, ``3.5``, ``4.5``).  Other positive
    values use the standard Bessel-function formula.
    """

    length_scale: float = 1.0
    nu: float = 1.5
    variance: float = 1.0

    name: ClassVar[str] = "matern"
    is_stationary: ClassVar[bool] = True
    is_constant_diagonal: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if not np.isfinite(self.length_scale) or self.length_scale <= 0:
            raise ValueError("length_scale must be finite and positive")
        if not np.isfinite(self.nu) or self.nu <= 0:
            raise ValueError("nu must be finite and positive")
        if not np.isfinite(self.variance) or self.variance <= 0:
            raise ValueError("variance must be finite and positive")

    def __call__(self, X: object, Y: object) -> np.ndarray:
        X_arr = as_points(X, name="X")
        Y_arr = as_points(Y, name="Y")
        r = np.sqrt(pairwise_sq_dists(X_arr, Y_arr)) / self.length_scale
        if self.nu == 0.5:
            value = np.exp(-r)
        elif self.nu == 1.5:
            z = np.sqrt(3.0) * r
            value = (1.0 + z) * np.exp(-z)
        elif self.nu == 2.5:
            z = np.sqrt(5.0) * r
            value = (1.0 + z + z * z / 3.0) * np.exp(-z)
        elif self.nu == 3.5:
            z = np.sqrt(7.0) * r
            value = (1.0 + z + 2.0 * z**2 / 5.0 + z**3 / 15.0) * np.exp(-z)
        elif self.nu == 4.5:
            z = 3.0 * r
            value = (
                1.0 + z + 3.0 * z**2 / 7.0 + 2.0 * z**3 / 21.0 + z**4 / 105.0
            ) * np.exp(-z)
        else:
            z = np.sqrt(2.0 * self.nu) * r
            value = np.empty_like(z)
            zero_mask = z == 0.0
            value[zero_mask] = 1.0
            z_nonzero = z[~zero_mask]
            prefactor = 2.0 ** (1.0 - self.nu) / gamma(self.nu)
            value[~zero_mask] = (
                prefactor * (z_nonzero**self.nu) * kv(self.nu, z_nonzero)
            )
        return self.variance * value

    def diag(self, X: object) -> np.ndarray:
        X_arr = as_points(X, name="X")
        return np.full(X_arr.shape[0], self.variance, dtype=float)
