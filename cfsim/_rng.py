"""Per-drone counter-based RNG for the numba kernel (splitmix64).

Each drone owns one uint64 state, so results are independent of thread scheduling (deterministic with
``prange``) and reset(mask) can reseed single drones.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30 = np.uint64(30)
_S27 = np.uint64(27)
_S31 = np.uint64(31)
_S11 = np.uint64(11)
_INV53 = 1.0 / 9007199254740992.0


@njit(inline="always", cache=True)
def next_u64(R, i):
    z = R[i] + _GOLD
    R[i] = z
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(inline="always", cache=True)
def uniform(R, i):
    """U[0, 1)"""
    return float(next_u64(R, i) >> _S11) * _INV53


@njit(inline="always", cache=True)
def normal(R, i):
    """N(0, 1) via Box-Muller (one variate per call)."""
    u1 = 1.0 - uniform(R, i)  # (0, 1]
    u2 = uniform(R, i)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def seeds(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(0, 2**63 - 1, n, dtype=np.int64).astype(np.uint64)
