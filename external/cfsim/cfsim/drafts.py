"""Gentle indoor air movement in a sealed room (research.md §7, ASSUMPTION) and inter-drone downwash (§1.9).

Drafts: per world (room), a 3-D Ornstein-Uhlenbeck air velocity, horizontal sigma_h (default 0.05 m/s, range
U[0, 0.15] when randomised, max sensible ~0.3), vertical sigma_v = 0.5 sigma_h, correlation time tau (default 3 s,
U[1, 10]). Optional slow spatial variation: ``n_modes`` random Fourier modes (wavelength 1-3 m) each with its own
OU amplitude, so drones in different parts of the room feel different air. All drones of a world share the field.
The air velocity enters the dynamics only through the drag model (air-relative velocity).

Downwash (stretch goal, ASSUMPTION calibrated to Neural-Swarm2): force on a lower drone
F_z = -A (T_upper / T_hover) (0.3 / dz) exp(-dxy^2 / (2 sigma^2)), A = 0.09 N, sigma = 0.05 + 0.15 dz,
active for 0.05 < dz < 1.5 m; computed at the command rate for drones in the same world.
"""
from __future__ import annotations

import numpy as np


class DraftField:
    def __init__(self, n_worlds: int, rng: np.random.Generator, sigma_h=0.05, tau=3.0, n_modes: int = 0,
                 randomize: bool = False):
        self.W = int(n_worlds)
        self.rng = rng
        self.n_modes = int(n_modes)
        self.randomize = randomize
        self.sigma_h0 = float(sigma_h)
        self.tau0 = float(tau)
        self.sigma_h = np.full(self.W, self.sigma_h0)
        self.tau = np.full(self.W, self.tau0)
        self.u = np.zeros((self.W, 3))                       # uniform component
        self.k = np.zeros((self.W, max(self.n_modes, 1), 3))  # wave vectors
        self.ph = np.zeros((self.W, max(self.n_modes, 1)))
        self.amp = np.zeros((self.W, max(self.n_modes, 1), 3))
        self.reset(np.ones(self.W, bool))

    def _sig3(self, w):
        s = self.sigma_h[w]
        return np.stack([s, s, 0.5 * s], axis=-1)

    def reset(self, wmask):
        w = np.flatnonzero(wmask)
        if w.size == 0:
            return
        rng = self.rng
        if self.randomize:
            self.sigma_h[w] = rng.uniform(0.0, 0.15, w.size)
            self.tau[w] = rng.uniform(1.0, 10.0, w.size)
        else:
            self.sigma_h[w] = self.sigma_h0
            self.tau[w] = self.tau0
        sig = self._sig3(w)
        n_frac = 0.5 if self.n_modes > 0 else 0.0   # half the variance in the spatial modes
        self.u[w] = rng.normal(size=(w.size, 3)) * sig * np.sqrt(1 - n_frac)
        if self.n_modes > 0:
            lam = rng.uniform(1.0, 3.0, (w.size, self.n_modes))
            d = rng.normal(size=(w.size, self.n_modes, 3))
            d[..., 2] *= 0.3
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            self.k[w] = d * (2 * np.pi / lam)[..., None]
            self.ph[w] = rng.uniform(0, 2 * np.pi, (w.size, self.n_modes))
            self.amp[w] = rng.normal(size=(w.size, self.n_modes, 3)) * sig[:, None, :] * np.sqrt(
                n_frac * 2.0 / self.n_modes)

    def step(self, dt: float):
        a = np.exp(-dt / self.tau)[:, None]
        b = np.sqrt(1 - a * a)
        sig = self._sig3(np.arange(self.W))
        n_frac = 0.5 if self.n_modes > 0 else 0.0
        self.u = a * self.u + b * sig * np.sqrt(1 - n_frac) * self.rng.normal(size=(self.W, 3))
        if self.n_modes > 0:
            sm = sig[:, None, :] * np.sqrt(n_frac * 2.0 / self.n_modes)
            self.amp = a[:, None] * self.amp + b[:, None] * sm * self.rng.normal(size=self.amp.shape)

    def velocity(self, world_id: np.ndarray, pos: np.ndarray) -> np.ndarray:
        v = self.u[world_id].copy()
        if self.n_modes > 0:
            phase = np.einsum("nmk,nk->nm", self.k[world_id], pos) + self.ph[world_id]
            v += np.einsum("nm,nmk->nk", np.sin(phase), self.amp[world_id])
        return v


def downwash_forces(pos: np.ndarray, thrust_total: np.ndarray, hover_thrust: np.ndarray, k: int,
                    A: float = 0.09) -> np.ndarray:
    """(N,3) world force on each drone from all drones above it in the same world. Drones of a world are
    contiguous blocks of ``k`` (world_id = i // k); cost O(N k)."""
    n = pos.shape[0]
    W = n // k
    P = pos.reshape(W, k, 3)
    T = (thrust_total / hover_thrust).reshape(W, 1, k)
    dz = P[:, None, :, 2] - P[:, :, None, 2]               # [w, i, j] = height of j above i
    dxy2 = ((P[:, None, :, :2] - P[:, :, None, :2]) ** 2).sum(-1)
    act = (dz > 0.05) & (dz < 1.5)
    F = np.zeros((n, 3))
    if not act.any():
        return F
    dzc = np.where(act, dz, 1.0)
    sig = 0.05 + 0.15 * dzc
    f = A * T * (0.3 / dzc) * np.exp(-dxy2 / (2 * sig * sig))
    F[:, 2] = -np.where(act, f, 0.0).sum(axis=2).reshape(n)
    return F
