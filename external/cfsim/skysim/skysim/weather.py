"""Weather: the wind field the aircraft flies through, batched over N envs.

Total wind at the aircraft = mean wind + thermal updraft + discrete gust + turbulence.

Why it matters for flight: an aircraft flies relative to the AIR. A steady wind makes the ground
track drift (the autopilot must crab into it); wind that changes along the flight path (shear,
gusts, turbulence) changes the airspeed and angle of attack suddenly, which bumps the aircraft
around and can push it toward a stall; rising air (thermals) gives free climb, sinking air costs
altitude.

Components (each is a separate class so a second aircraft can later share the *fields* —
mean wind, thermals, gusts — while keeping its *own* turbulence state):
- `mean_wind`  : power-law (Hellmann) shear + Ekman veer with height.               [shared]
- `Thermals`   : up to 6 drifting Allen-style updraft columns per env.               [shared]
- `Gusts`      : discrete MIL-F-8785C "1-cosine" gusts with Poisson onsets.          [shared]
- `Turbulence` : Dryden low-altitude model (MIL-F-8785C), first-order filters whose
                 time constant L/V follows the aircraft's airspeed.                  [per aircraft]
- `Weather`    : facade owning one of each (plus helpers to make more Turbulence instances).

Frame: ENU (x east, y north, z up, metres AGL). All outputs (N, 3) m/s, wind blowing TOWARD.
"""
from __future__ import annotations

import numpy as np

from .config import MAX_THERMALS, Conditions

FT = 0.3048                       # metres per foot
ARENA_HALF = 500.0                # m, arena is [-500, 500]^2
THERMAL_DOMAIN_HALF = 600.0       # m, thermals live (and wrap around) in a slightly larger box
THERMAL_FULL_HEIGHT = 60.0        # m AGL at which a thermal reaches full strength
THERMAL_DRIFT_HEIGHT = 100.0      # m AGL, thermals drift with the mean wind at this height
GUST_VERTICAL_FULL_HEIGHT = 50.0  # m AGL, vertical gusts are suppressed by the ground below this
MIN_AIRSPEED = 3.0                # m/s floor for L/V (avoids division by ~0)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------------------------------------
# Mean wind
# ---------------------------------------------------------------------------------------------
def wind_direction_from_rad(z, cond: Conditions):
    """Meteorological 'from' direction (rad, clockwise from north) at height z, including veer.

    Veer: friction slows the wind near the ground, so the Coriolis force there is weaker and the
    wind is turned toward low pressure; higher up it turns clockwise (northern hemisphere Ekman
    spiral). Referenced to 10 m AGL; constant below 10 m.
    """
    z = np.asarray(z, dtype=np.float64)
    deg = cond.wind_from_deg + cond.veer_deg_per_100m * np.maximum(z - 10.0, 0.0) / 100.0
    return np.deg2rad(deg)


def mean_wind_speed(z, cond: Conditions):
    """Mean horizontal wind speed (m/s) at height z (m AGL): Hellmann power law U10 (z/10)^alpha.

    Wind shear: the ground drags on the air, so wind is weak near the surface and grows with height.
    A glider descending into a strong shear loses airspeed — a classic landing hazard.
    """
    z = np.maximum(np.asarray(z, dtype=np.float64), 1.0)
    return cond.wind_speed_mps * (z / 10.0) ** cond.shear_exponent


def mean_wind(pos, cond: Conditions):
    """Mean wind vector (N, 3) at positions pos (N, 3): blowing TOWARD, v = -U [sin f, cos f, 0]."""
    z = pos[:, 2]
    u = mean_wind_speed(z, cond)
    f = wind_direction_from_rad(z, cond)
    out = np.zeros((cond.n, 3))
    out[:, 0] = -u * np.sin(f)
    out[:, 1] = -u * np.cos(f)
    return out


def mean_wind_at_height(z, cond: Conditions):
    """Convenience: mean wind (N, 3) at a single height z (scalar or (N,)) for every env."""
    pos = np.zeros((cond.n, 3))
    pos[:, 2] = z
    return mean_wind(pos, cond)


# ---------------------------------------------------------------------------------------------
# Thermals
# ---------------------------------------------------------------------------------------------
class Thermals:
    """Up to 6 thermals per env: columns of rising air created by the sun heating the ground.

    Radial profile (Allen 2006 style, simplified): w(r) = w_peak (1 - (r/R)^2) exp(-(r/R)^2).
    Lift is strongest in the core (r=0), crosses zero at r=R and becomes a SINK RING just outside
    (minimum -w_peak e^-2 ≈ -0.135 w_peak at r = sqrt(2) R) where the air comes back down.
    Strength grows smoothly from 0 at the ground to full at ~60 m AGL (thermals need height to
    organise). Thermals drift downwind with the mean wind at 100 m and wrap around a 1.2 km box.

    Mass conservation: this profile's sink ring exactly cancels the core's updraft flux
    (∫ (1-x²) e^(-x²) 2πx dx = 0), so each thermal already carries its own compensating subsidence and
    the field's net vertical flux is zero. (An earlier version ALSO subtracted a uniform environmental
    sink = core flux / domain area, which double-counted the subsidence.) `env_sink` is kept as an
    explicit, opt-in extra uniform term (default 0) for experiments, e.g. a broad sink that is
    balanced by something not modelled here.
    """

    def __init__(self, n: int, k: int = MAX_THERMALS):
        self.n, self.k = n, k
        self.x = np.zeros((n, k))
        self.y = np.zeros((n, k))
        self.radius = np.full((n, k), 60.0)
        self.strength = np.zeros((n, k))
        self.active = np.zeros((n, k), dtype=bool)
        self.env_sink = np.zeros(n)   # m/s, optional extra uniform sink (default 0: profile is self-balancing)

    def reset(self, mask, cond: Conditions, rng: np.random.Generator):
        idx = np.flatnonzero(_as_mask(mask, self.n))
        m = idx.size
        if m == 0:
            return
        shape = (m, self.k)
        self.x[idx] = rng.uniform(-ARENA_HALF, ARENA_HALF, shape)
        self.y[idx] = rng.uniform(-ARENA_HALF, ARENA_HALF, shape)
        self.radius[idx] = rng.uniform(30.0, 120.0, shape)
        self.strength[idx] = cond.thermal_strength_mps[idx, None] * rng.uniform(0.5, 1.0, shape)
        n_th = np.clip(np.round(cond.n_thermals[idx]), 0, self.k).astype(int)
        self.active[idx] = np.arange(self.k)[None, :] < n_th[:, None]
        self._update_env_sink(idx)

    def _update_env_sink(self, idx):
        """No extra sink: the Allen-style ring already compensates each core's flux (net flux 0)."""
        self.env_sink[idx] = 0.0

    @staticmethod
    def core_flux(strength, radius):
        """Updraft volume flux [m^3/s] of a thermal core (r < R): w_peak pi R^2 / e (= its ring's sink flux)."""
        return strength * np.pi * radius ** 2 / np.e

    def advance(self, dt: float, drift_wind):
        """Move thermals with the (N, 3) drift wind; wrap around the thermal domain."""
        L = THERMAL_DOMAIN_HALF
        self.x = (self.x + drift_wind[:, 0:1] * dt + L) % (2 * L) - L
        self.y = (self.y + drift_wind[:, 1:2] * dt + L) % (2 * L) - L

    def updraft(self, pos):
        """Vertical air velocity (N,) at positions (N, 3) from all thermals + environmental sink."""
        px, py, pz = pos[:, 0], pos[:, 1], pos[:, 2]
        w = np.zeros(self.n)
        for j in range(self.k):  # loop over ≤6 thermals, vectorised over envs
            r2 = ((px - self.x[:, j]) ** 2 + (py - self.y[:, j]) ** 2) / self.radius[:, j] ** 2
            w += self.active[:, j] * self.strength[:, j] * (1.0 - r2) * np.exp(-np.minimum(r2, 50.0))
        w -= self.env_sink
        return w * _smoothstep(pz / THERMAL_FULL_HEIGHT)

    def as_list(self, i: int) -> list[dict]:
        """Active thermals of env i as plain dicts (UI/JSON): x, y, radius, strength."""
        return [
            {"x": float(self.x[i, j]), "y": float(self.y[i, j]),
             "radius": float(self.radius[i, j]), "strength": float(self.strength[i, j])}
            for j in range(self.k) if self.active[i, j]
        ]


# ---------------------------------------------------------------------------------------------
# Discrete gusts
# ---------------------------------------------------------------------------------------------
class Gusts:
    """Discrete gusts with the MIL-F-8785C "1-cosine" shape.

    A gust is a short, sharp change in wind (e.g. a downburst edge or the wake of a building/tree
    line). The 1-cosine shape v(tau) = A/2 (1 - cos(2 pi tau / D)) rises smoothly from 0 to the peak A
    at tau = D/2 and back to 0 at tau = D, so there are no unphysical jumps. Onsets are a Poisson
    process (rate gust_rate_per_min); amplitude uniform in [0.25, 1] * gust_max; duration 1-4 s;
    direction: random azimuth, mostly horizontal (elevation ~ N(0, 15°), clipped ±45°). One gust at a
    time per env. Vertical part is faded out near the ground (the ground blocks vertical motion).
    """

    def __init__(self, n: int):
        self.n = n
        self.active = np.zeros(n, dtype=bool)
        self.tau = np.zeros(n)        # s since onset
        self.duration = np.ones(n)    # s
        self.amp = np.zeros((n, 3))   # peak gust vector, m/s
        self.rate = np.zeros(n)       # 1/s
        self.max_amp = np.zeros(n)    # m/s

    def reset(self, mask, cond: Conditions, rng: np.random.Generator):
        sel = _as_mask(mask, self.n)
        self.active[sel] = False
        self.tau[sel] = 0.0
        self.amp[sel] = 0.0
        self.rate[sel] = np.maximum(cond.gust_rate_per_min[sel], 0.0) / 60.0
        self.max_amp[sel] = np.maximum(cond.gust_max_mps[sel], 0.0)

    def advance(self, dt: float, rng: np.random.Generator):
        """Age running gusts, end finished ones, start new ones (Poisson onsets)."""
        self.tau = np.where(self.active, self.tau + dt, 0.0)
        self.active &= self.tau < self.duration
        p_onset = 1.0 - np.exp(-self.rate * dt)
        start = (~self.active) & (rng.random(self.n) < p_onset) & (self.max_amp > 0)
        idx = np.flatnonzero(start)
        if idx.size:
            m = idx.size
            mag = self.max_amp[idx] * rng.uniform(0.25, 1.0, m)
            az = rng.uniform(0.0, 2 * np.pi, m)
            el = np.clip(rng.normal(0.0, np.deg2rad(15.0), m), -np.pi / 4, np.pi / 4)
            self.amp[idx] = mag[:, None] * np.stack(
                [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
            self.duration[idx] = rng.uniform(1.0, 4.0, m)
            self.tau[idx] = 0.0
            self.active[idx] = True

    @staticmethod
    def shape(tau, duration):
        """1-cosine profile in [0, 1]: 0 at tau=0, 1 at tau=D/2, 0 at tau=D (and 0 outside)."""
        inside = (tau >= 0) & (tau <= duration)
        return np.where(inside, 0.5 * (1.0 - np.cos(2 * np.pi * tau / np.maximum(duration, 1e-6))), 0.0)

    def velocity(self, pos):
        """Gust wind (N, 3) at the aircraft."""
        g = self.amp * (self.active * self.shape(self.tau, self.duration))[:, None]
        g[:, 2] *= _smoothstep(pos[:, 2] / GUST_VERTICAL_FULL_HEIGHT)
        return g


# ---------------------------------------------------------------------------------------------
# Dryden turbulence
# ---------------------------------------------------------------------------------------------
def dryden_low_altitude(h_m, w20_mps):
    """MIL-F-8785C low-altitude (h < 1000 ft) Dryden intensities and length scales.

    Inputs: height AGL (m) and wind speed at 20 ft (m/s). Computed in feet (as in the standard),
    h clamped to [10, 1000] ft. Returns (sigma_u, sigma_v, sigma_w) in m/s and (L_u, L_v, L_w) in m:
        sigma_w = 0.1 W20,   sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4
        L_w = h,             L_u = L_v = h / (0.177 + 0.000823 h)^1.2
    Near the ground eddies are small (short L) and horizontal gusts dominate; higher up they grow.
    """
    h_ft = np.clip(np.asarray(h_m, dtype=np.float64) / FT, 10.0, 1000.0)
    base = 0.177 + 0.000823 * h_ft
    sigma_w = 0.1 * w20_mps                       # ratio — units cancel, stays m/s
    sigma_u = sigma_w / base ** 0.4
    L_w = h_ft * FT
    L_u = h_ft / base ** 1.2 * FT
    return (sigma_u, sigma_u.copy(), sigma_w), (L_u, L_u.copy(), L_w)


class Turbulence:
    """Continuous random turbulence (Dryden spectra, MIL-F-8785C low altitude) for ONE aircraft.

    Turbulence is a 'frozen' random velocity field; the aircraft flies through it at airspeed V, so
    an eddy of size L passes in time L/V. Each axis is a first-order Gauss-Markov (Ornstein-Uhlenbeck)
    process with time constant tau = L/V, discretised exactly:
        eta[k+1] = a eta[k] + sqrt(1 - a^2) xi,   a = exp(-V dt / L),   xi ~ N(0, 1)
        turb = sigma * eta
    The unit-variance state eta keeps the long-run std exactly sigma even when sigma or L change with
    height. (The Dryden u spectrum is exactly first-order; the v/w spectra are 2nd-order in the
    standard — we use first-order for all axes, matching the spectra's variance and scale.)

    Intensities: mechanical (from the wind at 20 ft) plus a convective part from thermal activity
    (in a sunny boundary layer sigma_w ≈ 0.4 w*, sigma_u ≈ 0.35 w*, with w* ~ thermal strength),
    combined in quadrature and multiplied by turbulence_scale.
    Axes: u along the mean wind, v lateral (90° left of it), w vertical — rotated into ENU.
    """

    CONV_SIGMA_UV = 0.35   # convective horizontal sigma per m/s of thermal strength
    CONV_SIGMA_W = 0.40    # convective vertical sigma per m/s of thermal strength

    def __init__(self, n: int):
        self.n = n
        self.eta = np.zeros((n, 3))   # unit-variance filter states (u, v, w)
        self.last_sigma = np.zeros((n, 3))
        self.last_length = np.ones((n, 3))

    def reset(self, mask, cond: Conditions, rng: np.random.Generator):
        """Start each selected env in the stationary distribution (no warm-up transient)."""
        sel = _as_mask(mask, self.n)
        self.eta[sel] = rng.standard_normal((int(sel.sum()), 3))

    def intensities(self, pos, cond: Conditions):
        """(sigma (N,3), length (N,3)) for axes (u, v, w) at the aircraft's height."""
        z = pos[:, 2]
        w20 = mean_wind_speed(np.full(self.n, 20.0 * FT), cond)
        (su, sv, sw), (lu, lv, lw) = dryden_low_altitude(z, w20)
        ts = np.maximum(cond.thermal_strength_mps, 0.0) * _smoothstep(z / THERMAL_FULL_HEIGHT)
        scale = np.maximum(cond.turbulence_scale, 0.0)
        sigma = np.stack([
            scale * np.hypot(su, self.CONV_SIGMA_UV * ts),
            scale * np.hypot(sv, self.CONV_SIGMA_UV * ts),
            scale * np.hypot(sw, self.CONV_SIGMA_W * ts),
        ], axis=1)
        length = np.stack([lu, lv, lw], axis=1)
        return sigma, length

    def step(self, dt: float, pos, airspeed, cond: Conditions, rng: np.random.Generator):
        """Advance the filters by dt and return the turbulence wind (N, 3) in ENU."""
        v = np.maximum(np.nan_to_num(np.asarray(airspeed, dtype=np.float64), nan=MIN_AIRSPEED), MIN_AIRSPEED)
        sigma, length = self.intensities(pos, cond)
        a = np.exp(-(v[:, None] * dt) / length)
        self.eta = a * self.eta + np.sqrt(1.0 - a * a) * rng.standard_normal((self.n, 3))
        self.last_sigma, self.last_length = sigma, length
        uvw = sigma * self.eta
        # Rotate (along-wind, lateral-left, up) into ENU using the local mean wind direction.
        f = wind_direction_from_rad(pos[:, 2], cond)
        along = np.stack([-np.sin(f), -np.cos(f)], axis=1)   # unit vector the wind blows toward
        left = np.stack([-along[:, 1], along[:, 0]], axis=1)  # rotated +90° (CCW)
        out = np.empty((self.n, 3))
        out[:, :2] = uvw[:, 0:1] * along + uvw[:, 1:2] * left
        out[:, 2] = uvw[:, 2]
        return out


# ---------------------------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------------------------
class Weather:
    """All weather for N envs. Typical use:

        wx = Weather(n)
        wx.reset(None, cond, rng)                 # all envs (or a bool mask for auto-reset)
        wind = wx.step(dt, pos, airspeed, t)      # (N, 3) total wind at the aircraft
        wx.components()                           # {'mean','thermal','gust','turb','total'} (N, 3)

    Two-aircraft use (later): call `advance(dt)` once per step for the shared fields, then
    `sample(dt, pos_i, airspeed_i, turb_i)` per aircraft, each with its own `Turbulence`
    (create with `new_turbulence()` and reset it alongside via `reset(..., extra_turbulence=[...])`).
    """

    def __init__(self, n: int, rng: np.random.Generator | None = None):
        self.n = n
        self.rng = rng if rng is not None else np.random.default_rng()
        self.cond: Conditions | None = None
        self.thermals = Thermals(n)
        self.gusts = Gusts(n)
        self.turbulence = Turbulence(n)
        self._last: dict = {}

    def new_turbulence(self) -> Turbulence:
        """A fresh per-aircraft turbulence state (for an additional aircraft sharing this weather)."""
        return Turbulence(self.n)

    def reset(self, mask, cond: Conditions, rng: np.random.Generator | None = None,
              extra_turbulence: list[Turbulence] | tuple = ()):
        """(Re)initialise the envs selected by `mask` (bool (N,), index array, or None = all).

        `cond` is the full-N Conditions (already updated for the reset envs); it is kept by reference,
        so later in-place `cond.assign(...)` updates are seen automatically.
        """
        if rng is not None:
            self.rng = rng
        self.cond = cond
        for comp in (self.thermals, self.gusts, self.turbulence, *extra_turbulence):
            comp.reset(mask, cond, self.rng)

    def advance(self, dt: float):
        """Advance the shared fields (thermal drift, gust timing) by dt."""
        drift = mean_wind_at_height(THERMAL_DRIFT_HEIGHT, self.cond)
        self.thermals.advance(dt, drift)
        self.gusts.advance(dt, self.rng)

    def sample(self, dt: float, pos, airspeed, turbulence: Turbulence | None = None) -> dict:
        """Wind components at `pos` (N, 3); steps `turbulence` (default: this aircraft's) by dt."""
        pos = np.nan_to_num(np.asarray(pos, dtype=np.float64))
        turb = self.turbulence if turbulence is None else turbulence
        comps = {
            "mean": mean_wind(pos, self.cond),
            "thermal": np.zeros((self.n, 3)),
            "gust": self.gusts.velocity(pos),
            "turb": turb.step(dt, pos, airspeed, self.cond, self.rng),
        }
        comps["thermal"][:, 2] = self.thermals.updraft(pos)
        comps["total"] = comps["mean"] + comps["thermal"] + comps["gust"] + comps["turb"]
        return comps

    def step(self, dt: float, pos, airspeed, t: float | None = None):
        """Advance the weather by dt and return the total wind (N, 3) at the aircraft.

        `t` (s) is accepted for API symmetry/logging; the state machine keeps its own clocks.
        """
        self.advance(dt)
        self._last = self.sample(dt, pos, airspeed)
        return self._last["total"]

    def components(self) -> dict:
        """Last step's wind split into 'mean', 'thermal', 'gust', 'turb', 'total' (each (N, 3)),
        plus 'turb_sigma' (N, 3) Dryden intensities (u, v, w) used."""
        out = dict(self._last)
        out["turb_sigma"] = self.turbulence.last_sigma
        return out

    def thermal_list(self, i: int) -> list[dict]:
        """Active thermals of env i for the UI: [{'x','y','radius','strength'}]."""
        return self.thermals.as_list(i)


def _as_mask(mask, n: int) -> np.ndarray:
    """None -> all True; bool or index array -> bool mask of shape (n,)."""
    if mask is None:
        return np.ones(n, dtype=bool)
    mask = np.asarray(mask)
    if mask.dtype == bool:
        return mask
    sel = np.zeros(n, dtype=bool)
    sel[mask] = True
    return sel
