"""Unchanged uniform proposal on the five-dimensional unit cube."""
from numba import njit


@njit
def prepare(nodes, m, ell):
    return 0


@njit
def propose(x, nodes, m, ell, state, rng):
    x[:] = rng.random(5)
    return rng.random(), True
