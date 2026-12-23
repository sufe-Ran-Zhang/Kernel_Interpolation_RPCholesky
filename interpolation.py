"""Only the interpolation and finite P-greedy support used by these experiments.

Extracted without numerical changes from the original MIT-licensed rpcinterp
snapshot; unused kernels, domains and selection algorithms have been removed.
See LICENSE and REORGANIZATION.json for provenance.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar
import time
import numpy as np
import scipy.linalg as sla
from scipy.spatial.distance import cdist

def positive_integer(value: object, *, name: str) -> int:
    """Return ``value`` as a positive integer without silent truncation."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        converted = int(value)
        is_integral = bool(converted == value)
    except (TypeError, ValueError, OverflowError):
        converted = 0
        is_integral = False
    if converted <= 0 or not is_integral:
        raise ValueError(f"{name} must be a positive integer")
    return converted


def as_points(points: object, *, name: str = "points") -> np.ndarray:
    """Return a finite floating-point array with shape ``(n, d)``."""

    array = np.asarray(points, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape (n, d)")
    if array.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one point")
    if array.shape[1] == 0:
        raise ValueError(f"{name} must have positive ambient dimension")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def as_values(values: object, *, name: str = "values") -> np.ndarray:
    """Return a finite one- or two-dimensional value array."""

    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim > 2:
        raise ValueError(f"{name} must be one- or two-dimensional")
    if array.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def pairwise_sq_dists(
    x: object, y: object, *, length_scales: np.ndarray | None = None
) -> np.ndarray:
    """Compute distances from coordinate differences, without norm subtraction.

    Optional length scales weight the differences after subtraction. Dividing
    large coordinates before subtracting can also lose small separations.
    """

    x_array = as_points(x, name="X")
    y_array = as_points(y, name="Y")
    if x_array.shape[1] != y_array.shape[1]:
        raise ValueError("X and Y must have the same ambient dimension")
    if length_scales is None:
        return cdist(x_array, y_array, metric="sqeuclidean")
    return cdist(
        x_array, y_array, metric="sqeuclidean", w=1.0 / np.square(length_scales)
    )


class Kernel(ABC):
    """Abstract base class for strictly positive definite kernels."""

    name: ClassVar[str] = "kernel"
    is_stationary: ClassVar[bool] = False
    is_constant_diagonal: ClassVar[bool] = False

    @abstractmethod
    def __call__(self, X: object, Y: object) -> np.ndarray:
        """Evaluate the kernel matrix ``k(X, Y)``."""

    def diag(self, X: object) -> np.ndarray:
        """Evaluate the diagonal values ``k(x_i, x_i)``."""

        X_arr = as_points(X, name="X")
        return np.diag(self(X_arr, X_arr)).copy()


@dataclass(frozen=True)
class Selection:
    """Selected nodes and the Cholesky factor generated during selection.

    Parameters
    ----------
    nodes : np.ndarray
        Selected nodes, shape ``(rank, dim)``.
    cholesky : np.ndarray
        Lower-triangular Cholesky factor of ``kernel(nodes, nodes)``,
        shape ``(rank, rank)``.
    indices : np.ndarray or None
        Indices into the original candidate set (finite methods only).
    attempts : int or None
        Total number of proposals or candidate evaluations.
    optimizations : int or None
        Number of envelope-optimizer calls (Algorithm 4 only).
    attempts_at_nodes : tuple of int or None
        Cumulative proposal count when each nested node was accepted.  This is
        recorded for continuous nested RPCholesky variants and is ``None`` for
        methods that do not expose per-node proposal counts.
    optimizations_at_nodes : tuple of int or None
        Cumulative optimizer-call count when each optimized RPCholesky node was
        accepted.  ``None`` for methods without optimizer calls.
    node_times : tuple of float or None
        Cumulative wall-clock seconds from algorithm entry to acceptance
        of each node.  ``node_times[i]`` is the time when node ``i+1``
        was accepted.  ``None`` for non-nested methods where per-node
        timing is not meaningful (CVS, approximate Fekete points).
    """

    nodes: np.ndarray
    cholesky: np.ndarray
    indices: np.ndarray | None = None
    attempts: int | None = None
    optimizations: int | None = None
    attempts_at_nodes: tuple[int, ...] | None = None
    optimizations_at_nodes: tuple[int, ...] | None = None
    node_times: tuple[float, ...] | None = None

    @property
    def rank(self) -> int:
        return int(self.nodes.shape[0])


def kernel_diagonal(kernel: Any, points: np.ndarray) -> np.ndarray:
    """Evaluate and validate one positive kernel diagonal value per point."""

    values = np.asarray(kernel.diag(points), dtype=float).reshape(-1)
    if values.shape != (points.shape[0],):
        raise ValueError("kernel.diag(points) must return one value per point")
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("kernel diagonal must be finite and positive")
    return values


def validate_cholesky(factor: object, size: int) -> np.ndarray:
    """Validate a finite lower-triangular Cholesky factor."""

    L = np.asarray(factor, dtype=float)
    if L.shape != (size, size):
        raise ValueError("Cholesky factor has incompatible shape")
    if not np.all(np.isfinite(L)):
        raise ValueError("Cholesky factor must be finite")
    scale = max(float(np.max(np.abs(L), initial=0.0)), 1.0)
    tolerance = 100.0 * np.finfo(float).eps * max(1, size) * scale
    if np.max(np.abs(np.triu(L, 1)), initial=0.0) > tolerance:
        raise ValueError("Cholesky factor must be lower triangular")
    if np.any(np.diag(L) <= 0.0):
        raise ValueError("Cholesky factor must have a positive diagonal")
    return np.tril(L).copy()


class FiniteCholesky:
    """Residual Cholesky factorization on a fixed candidate set."""

    def __init__(self, kernel: Any, candidates: object, *, pivot_tol: float):
        self.kernel = kernel
        self.candidates = as_points(candidates, name="candidates")
        self.pivot_tol = _nonnegative(pivot_tol, "pivot_tol")
        self.residual = kernel_diagonal(kernel, self.candidates)
        self._scale = max(float(np.max(self.residual)), 1.0)
        self._basis = np.empty((self.candidates.shape[0], 0))
        self._indices: list[int] = []

    @property
    def rank(self) -> int:
        return len(self._indices)

    @property
    def indices(self) -> np.ndarray:
        return np.asarray(self._indices, dtype=int)

    @property
    def nodes(self) -> np.ndarray:
        return self.candidates[self.indices]

    @property
    def factor(self) -> np.ndarray:
        return self._basis[self.indices].copy()

    def add(self, index: int) -> float:
        index = int(index)
        if index < 0 or index >= self.candidates.shape[0]:
            raise IndexError("candidate index out of range")
        if index in self._indices:
            raise ValueError("candidate has already been selected")

        column = np.asarray(
            self.kernel(self.candidates, self.candidates[index : index + 1]),
            dtype=float,
        ).reshape(-1)
        if column.shape != (self.candidates.shape[0],):
            raise ValueError("kernel column has incompatible shape")
        if self.rank:
            column = column - self._basis @ self._basis[index]

        pivot = _pivot(float(column[index]), self._scale, self.rank)
        if pivot <= self.pivot_tol:
            raise np.linalg.LinAlgError("residual pivot is numerically zero")

        basis = column / np.sqrt(pivot)
        if self.rank:
            previous = self.indices
            tolerance = _roundoff_tolerance(
                self._scale,
                self.rank,
            ) / np.sqrt(pivot)
            if np.max(np.abs(basis[previous]), initial=0.0) > tolerance:
                raise np.linalg.LinAlgError("inconsistent Cholesky update")
            basis[previous] = 0.0

        updated = self.residual - basis * basis
        updated = _residual(updated, self._scale, self.rank + 1)
        self._basis = np.column_stack([self._basis, basis])
        self._indices.append(index)
        updated[self.indices] = 0.0
        self.residual = updated
        return pivot


def _pivot(value: float, scale: float, rank: int) -> float:
    if not np.isfinite(value):
        raise np.linalg.LinAlgError("residual pivot is not finite")
    tolerance = _roundoff_tolerance(scale, rank)
    if value < -tolerance:
        raise np.linalg.LinAlgError(
            "negative residual pivot; kernel may not be positive semidefinite"
        )
    return max(value, 0.0)


def _residual(values: np.ndarray, scale: float, rank: int) -> np.ndarray:
    if not np.all(np.isfinite(values)):
        raise np.linalg.LinAlgError("residual diagonal is not finite")
    tolerance = _roundoff_tolerance(scale, rank)
    if np.min(values, initial=0.0) < -tolerance:
        raise np.linalg.LinAlgError(
            "negative residual diagonal; kernel may not be positive semidefinite"
        )
    return np.maximum(values, 0.0)


def _roundoff_tolerance(scale: float, rank: int) -> float:
    return 1000.0 * np.finfo(float).eps * max(1, rank) * max(1.0, scale)


def _nonnegative(value: object, name: str) -> float:
    converted = float(value)
    if not np.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return converted


class KernelInterpolant:
    """The kernel interpolant through supplied nodes and values."""

    def __init__(
        self,
        kernel: Any,
        nodes: object,
        values: object,
        *,
        cholesky: object | None = None,
        check_cholesky: bool = True,
    ):
        self.kernel = kernel
        self.nodes = as_points(nodes, name="nodes")
        data = as_values(values, name="values")
        if data.shape[0] != self.nodes.shape[0]:
            raise ValueError("values must have one row per node")

        if cholesky is None:
            matrix = np.asarray(kernel(self.nodes, self.nodes), dtype=float)
            if matrix.shape != (self.nodes.shape[0], self.nodes.shape[0]):
                raise ValueError("kernel matrix has incompatible shape")
            matrix = 0.5 * (matrix + matrix.T)
            factor = sla.cholesky(matrix, lower=True, check_finite=True)
        else:
            factor = validate_cholesky(cholesky, self.nodes.shape[0])
            if check_cholesky:
                _check_cholesky_matches_kernel(kernel, self.nodes, factor)

        transformed = sla.solve_triangular(
            factor,
            data,
            lower=True,
            check_finite=False,
        )
        self.coefficients = sla.solve_triangular(
            factor.T,
            transformed,
            lower=False,
            check_finite=False,
        )
        self.cholesky = factor

    def __call__(self, points: object) -> np.ndarray:
        X = as_points(points, name="points")
        values = np.asarray(self.kernel(X, self.nodes)) @ self.coefficients
        if values.ndim == 2 and values.shape[1] == 1:
            return values[:, 0]
        return values


def _check_cholesky_matches_kernel(
    kernel: Any,
    nodes: np.ndarray,
    factor: np.ndarray,
) -> None:
    matrix = np.asarray(kernel(nodes, nodes), dtype=float)
    if matrix.shape != (nodes.shape[0], nodes.shape[0]):
        raise ValueError("kernel matrix has incompatible shape")
    matrix = 0.5 * (matrix + matrix.T)
    reconstructed = factor @ factor.T
    scale = max(
        float(np.max(np.abs(matrix), initial=0.0)),
        float(np.max(np.abs(reconstructed), initial=0.0)),
        1.0,
    )
    tolerance = 1000.0 * np.finfo(float).eps * max(1, nodes.shape[0]) * scale
    if not np.allclose(reconstructed, matrix, rtol=1e-10, atol=tolerance):
        raise ValueError("Cholesky factor does not match kernel(nodes, nodes)")


def p_greedy(
    kernel: Any,
    candidates: object,
    n: int,
    *,
    pivot_tol: float = 1e-14,
) -> Selection:
    """Select finite candidates by maximizing the residual kernel diagonal."""

    points = as_points(candidates, name="candidates")
    count = _candidate_count(n, points.shape[0])
    t0 = time.perf_counter()
    state = FiniteCholesky(kernel, points, pivot_tol=pivot_tol)
    node_times: list[float] = []
    for _ in range(count):
        index = int(np.argmax(state.residual))
        if float(state.residual[index]) <= pivot_tol:
            raise np.linalg.LinAlgError(
                "candidate kernel has insufficient numerical rank"
            )
        state.add(index)
        node_times.append(time.perf_counter() - t0)
    return Selection(
        state.nodes, state.factor, state.indices, node_times=tuple(node_times)
    )


def _candidate_count(n: int, available: int) -> int:
    count = positive_integer(n, name="n")
    if count > available:
        raise ValueError("cannot select more nodes than candidates")
    return count


