"""Simulated on-board sensors. The autopilot (and later the RL policy) only ever sees these readings.

Sensors and the real-world error each one brings:

* **GPS** - position noise (1.5 m horizontal / 3 m vertical, 1 sigma), velocity noise 0.2 m/s, only 5 fixes
  per second (value held between fixes) and each fix is 0.2 s old when it arrives (latency). The reading
  carries its age (``gps_age_s``), like a real receiver's timestamp, so the user can extrapolate.
* **Barometric altimeter** - measures static pressure and converts it to altitude with the ISA formula
  referenced to the QNH the operator dialled in (with a random setting error of up to +-100 Pa ~ +-8 m).
  Because the real atmosphere is not ISA (hot/cold day, non-standard lapse rate) the altitude it reports is
  biased - this temperature error emerges naturally, exactly like on a real altimeter.
* **Pitot-static airspeed** - indicated airspeed from dynamic pressure. If the airframe ices up (ice > 0.4)
  and the pitot tube is not heated, the tube blocks: the reading freezes and then decays to ~0 as pressure
  leaks out. A classic cause of real accidents.
* **OAT** (outside air temperature), **attitude/heading** (IMU + magnetometer) with small noise.
* **Accelerometer load factor** ``load_factor`` (g): the IMU's body-z specific force = lift / weight, with
  0.04 g white noise + airframe vibration (0.03 g), what flight controllers use for AoA/stall estimation.
* **Ice detector** ``ice_detected`` (0/1): a vibrating-probe detector (like the Rosemount 0871 on real
  aircraft and some UAVs). It only trips while ice is actually *accreting* (detected from the probe
  icing up together with the airframe), stays latched ~2 s after accretion stops, and misses ~5 % of
  readings. It says nothing about how much ice is already on the wing.
* **Battery** ``battery_soc`` (0-1): state of charge from the battery monitor (voltage/coulomb counting),
  noise 0.015 plus a sag-dependent under-read at high current draw.
* **Marker** position is known exactly (it is a waypoint).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RHO_SL = 1.225
_ISA_EXP = 0.190263          # 1 / 5.25588
_ISA_H = 44330.77            # 288.15 / 0.0065  [m]


@dataclass
class SensorConfig:
    gps_sigma_h_m: float = 1.5
    gps_sigma_v_m: float = 3.0
    gps_vel_sigma_mps: float = 0.2
    gps_period_s: float = 0.2          # 5 Hz
    gps_latency_s: float = 0.2         # must be <= gps_period_s (single pending fix)
    baro_sigma_m: float = 0.3
    qnh_error_max_pa: float = 100.0
    ias_sigma_mps: float = 0.3
    pitot_block_ice: float = 0.4       # ice level that blocks an unheated pitot
    pitot_unblock_ice: float = 0.2     # blockage clears once ice melts below this
    pitot_decay_tau_s: float = 4.0     # blocked reading leaks towards 0 with this time constant
    oat_sigma_k: float = 0.5
    bank_sigma_rad: float = np.deg2rad(1.0)
    heading_sigma_rad: float = np.deg2rad(2.0)
    gamma_sigma_rad: float = np.deg2rad(0.5)
    nz_sigma_g: float = 0.05           # accelerometer noise incl. vibration (1 sigma)
    ice_detect_min_rate: float = 2e-3  # accretion rate [1/s] the probe can sense
    ice_detect_hold_s: float = 2.0     # latch time after accretion stops
    ice_detect_dropout: float = 0.05   # probability a reading misses ongoing icing
    soc_sigma: float = 0.015
    soc_sag_per_w: float = 1e-4        # under-read of SoC per W of electrical load (voltage sag)


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _get(obj, key):
    """Read ``key`` from a dict-like or attribute object (lets callers pass dicts or dataclasses)."""
    if isinstance(obj, dict):
        return obj[key]
    return getattr(obj, key)


class SensorSuite:
    """Batched sensor suite with per-env internal state (GPS buffers, QNH error, pitot blockage)."""

    def __init__(self, n: int, rng: np.random.Generator, config: SensorConfig | None = None):
        self.n = n
        self.rng = rng
        self.cfg = config or SensorConfig()
        self.qnh_error_pa = np.zeros(n)
        self.fresh = np.ones(n, dtype=bool)           # needs initialisation on next read
        self.next_fix_t = np.zeros(n)
        self.pend_pos = np.zeros((n, 3))
        self.pend_vel = np.zeros((n, 3))
        self.pend_t = np.zeros(n)
        self.has_pend = np.zeros(n, dtype=bool)
        self.gps_pos = np.zeros((n, 3))
        self.gps_vel = np.zeros((n, 3))
        self.gps_t = np.zeros(n)
        self.pitot_blocked = np.zeros(n, dtype=bool)
        self.pitot_frozen = np.zeros(n)
        self.pitot_block_t = np.zeros(n)
        self.prev_ice = np.zeros(n)
        self.prev_t = np.zeros(n)
        self.ice_last_t = np.full(n, -1e9)
        self.reset(None, rng)

    def reset(self, mask=None, rng: np.random.Generator | None = None) -> None:
        """Re-initialise sensors for envs in ``mask`` (all if None). New random QNH setting error."""
        if rng is not None:
            self.rng = rng
        m = np.ones(self.n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        k = int(m.sum())
        e = self.cfg.qnh_error_max_pa
        self.qnh_error_pa[m] = self.rng.uniform(-e, e, k)
        self.fresh[m] = True
        self.has_pend[m] = False
        self.pitot_blocked[m] = False
        self.pitot_frozen[m] = 0.0
        self.ice_last_t[m] = -1e9

    # ------------------------------------------------------------------------------------------------
    def _gps_noise(self, k):
        c = self.cfg
        pos = self.rng.normal(0.0, 1.0, (k, 3)) * np.array([c.gps_sigma_h_m, c.gps_sigma_h_m, c.gps_sigma_v_m])
        vel = self.rng.normal(0.0, c.gps_vel_sigma_mps, (k, 3))
        return pos, vel

    def _update_gps(self, pos, vel, t):
        c = self.cfg
        # brand-new envs: immediate fix, random phase of the 5 Hz clock
        f = self.fresh
        if f.any():
            k = int(f.sum())
            npos, nvel = self._gps_noise(k)
            self.gps_pos[f] = pos[f] + npos
            self.gps_vel[f] = vel[f] + nvel
            self.gps_t[f] = t[f]
            self.has_pend[f] = False
            self.next_fix_t[f] = t[f] + self.rng.uniform(0.0, c.gps_period_s, k)

        def publish():
            due = self.has_pend & (t >= self.pend_t + c.gps_latency_s - 1e-9)
            if due.any():
                k = int(due.sum())
                npos, nvel = self._gps_noise(k)
                self.gps_pos[due] = self.pend_pos[due] + npos
                self.gps_vel[due] = self.pend_vel[due] + nvel
                self.gps_t[due] = self.pend_t[due]
                self.has_pend[due] = False

        publish()                                   # deliver a fix measured ``latency`` ago
        cap = t >= self.next_fix_t - 1e-9           # receiver takes a new measurement
        if cap.any():
            self.pend_pos[cap] = pos[cap]
            self.pend_vel[cap] = vel[cap]
            self.pend_t[cap] = t[cap]
            self.has_pend[cap] = True
            self.next_fix_t[cap] = np.maximum(self.next_fix_t[cap] + c.gps_period_s, t[cap] + 1e-6)
        publish()                                   # only matters for zero latency

    def read(self, truth, air, cond, t, pitot_heater=None, marker=None) -> dict:
        """Sample all sensors.

        Args:
            truth: ``aircraft.AircraftState`` (uses pos, vel, v_air, tas, bank, ice, air_heading).
            air: dict/object with (N,) ``pressure_pa``, ``temp_k``, ``rho`` at the aircraft.
            cond: dict/object with (N,) ``qnh_pa`` and ``field_elevation_m``.
            t: (N,) or scalar time since episode start [s].
            pitot_heater: (N,) bool (e.g. ``params.pitot_heater``); None = no heater.
            marker: optional (N,3) marker position (known exactly), copied into the obs.

        Returns dict of arrays: gps_pos (N,3), gps_vel (N,3), gps_age_s, baro_alt_agl, static_pressure_pa,
        ias, oat_k, bank, heading, gamma, load_factor, ice_detected, battery_soc, t, [marker].
        """
        c = self.cfg
        n = self.n
        rng = self.rng
        t = np.broadcast_to(np.asarray(t, dtype=float), (n,)).astype(float)
        pos, vel = truth.pos, truth.vel

        self._update_gps(pos, vel, t)

        # Barometric altimeter: ISA altitude from measured static pressure vs. the dialled QNH.
        p_static = np.broadcast_to(np.asarray(_get(air, "pressure_pa"), float), (n,))
        temp_k = np.broadcast_to(np.asarray(_get(air, "temp_k"), float), (n,))
        rho = np.broadcast_to(np.asarray(_get(air, "rho"), float), (n,))
        qnh_set = np.broadcast_to(np.asarray(_get(cond, "qnh_pa"), float), (n,)) + self.qnh_error_pa
        field_elev = np.broadcast_to(np.asarray(_get(cond, "field_elevation_m"), float), (n,))
        p_meas = p_static * (1.0 + rng.normal(0.0, c.baro_sigma_m / 8400.0, n))   # ~0.3 m of pressure noise
        alt_msl = _ISA_H * (1.0 - (np.maximum(p_meas, 1.0) / qnh_set) ** _ISA_EXP)
        baro_agl = alt_msl - field_elev

        # Pitot: IAS from dynamic pressure 0.5*rho*V^2 = 0.5*rho0*IAS^2. Unheated pitot blocks with ice.
        ias_true = truth.tas * np.sqrt(rho / RHO_SL)
        ias_noisy = np.maximum(ias_true + rng.normal(0.0, c.ias_sigma_mps, n), 0.0)
        heater = np.zeros(n, bool) if pitot_heater is None else np.asarray(pitot_heater, bool)
        block_now = ~self.pitot_blocked & ~heater & (truth.ice > c.pitot_block_ice)
        self.pitot_frozen = np.where(block_now, ias_noisy, self.pitot_frozen)
        self.pitot_block_t = np.where(block_now, t, self.pitot_block_t)
        self.pitot_blocked = (self.pitot_blocked | block_now) & ~(truth.ice < c.pitot_unblock_ice)
        decayed = self.pitot_frozen * np.exp(-np.maximum(t - self.pitot_block_t, 0.0) / c.pitot_decay_tau_s)
        ias_meas = np.where(self.pitot_blocked, decayed, ias_noisy)

        # Ice detector: senses ongoing accretion only (probe ices like the airframe), latched, with dropouts.
        fresh_ice = self.fresh.copy()
        dt_r = np.maximum(t - self.prev_t, 1e-3)
        accreting = ~fresh_ice & ((truth.ice - self.prev_ice) / dt_r > c.ice_detect_min_rate)
        self.ice_last_t = np.where(accreting, t, self.ice_last_t)
        ice_det = ((t - self.ice_last_t) <= c.ice_detect_hold_s) & (rng.random(n) >= c.ice_detect_dropout)
        self.prev_ice = np.asarray(truth.ice, float).copy()
        self.prev_t = t.copy()
        # accelerometer (body-z specific force ~ lift / weight) and battery monitor
        nz = np.asarray(getattr(truth, "load_factor", np.ones(n)), float)
        soc = np.asarray(getattr(truth, "soc", np.ones(n)), float)
        p_w = np.asarray(getattr(truth, "power_w", np.zeros(n)), float)
        soc_meas = np.clip(soc - c.soc_sag_per_w * p_w + rng.normal(0.0, c.soc_sigma, n), 0.0, 1.0)

        gs = np.hypot(vel[:, 0], vel[:, 1])
        obs = {
            "t": t.copy(),
            "gps_pos": self.gps_pos.copy(),
            "gps_vel": self.gps_vel.copy(),
            "gps_age_s": t - self.gps_t,
            "baro_alt_agl": baro_agl,
            "static_pressure_pa": p_meas,
            "ias": ias_meas,
            "oat_k": temp_k + rng.normal(0.0, c.oat_sigma_k, n),
            "bank": truth.bank + rng.normal(0.0, c.bank_sigma_rad, n),
            "heading": _wrap(truth.air_heading + rng.normal(0.0, c.heading_sigma_rad, n)),
            "gamma": np.arctan2(vel[:, 2], np.maximum(gs, 1e-6)) + rng.normal(0.0, c.gamma_sigma_rad, n),
            "load_factor": nz + rng.normal(0.0, c.nz_sigma_g, n),
            "ice_detected": ice_det.astype(float),
            "battery_soc": soc_meas,
        }
        if marker is not None:
            obs["marker"] = np.broadcast_to(np.asarray(marker, float), (n, 3)).copy()
        self.fresh[:] = False
        return obs


OBS_VECTOR_FIELDS = (
    "rel_fwd/500", "rel_left/500", "rel_up/200", "dist_h/1000",
    "vel_fwd/20", "vel_left/20", "vel_up/10",
    "ias/20", "bank", "gamma", "cos_heading", "sin_heading",
    "baro_agl/400", "oat_c/30", "gps_age/0.4",
    # density altitude / battery / stall cues (static pressure + OAT -> density; accelerometer; ice probe)
    "static_p/101325", "battery_soc", "load_factor/2", "ice_detected",
    # GPS-vs-baro height discrepancy (baro bias measurement; appended later - keep the first 19 in place)
    "baro_minus_gps/10",
)
N_OBS_VECTOR_V1 = 19     # length of the original vector (old 19-input checkpoints use the first 19 fields)


def to_vector(obs: dict, marker=None) -> np.ndarray:
    """Flatten an obs dict into an (N, 20) float32 vector for RL (see ``OBS_VECTOR_FIELDS``).

    Marker-relative position and GPS velocity are rotated into the heading frame (forward/left/up) so the
    policy does not need to learn rotation invariance. Vertical offset uses the baro altitude. Static
    pressure and OAT together give air density (density altitude); battery SoC, accelerometer load factor
    and the ice detector let a policy sense battery state and stall/icing risk. Obs dicts from older code
    without the last three keys get neutral defaults (SoC 1, 1 g, no ice).

    The 20th field ``baro_minus_gps/10`` is (baro altitude - GPS altitude) / 10 m, with the GPS fix
    extrapolated over its age by the GPS vertical velocity (same latency compensation as the autopilot).
    It is the per-step measurement of the barometric bias (QNH-setting error + non-standard temperature;
    typically +-10 m) that the autopilot's complementary filter averages. Given as a *difference* rather
    than as a GPS-relative marker height because the latter would be ~collinear with ``rel_up`` (same tens
    of metres, differing by a few) and the network would have to learn a small difference of two large
    inputs; this way the smooth baro ``rel_up`` carries the geometry and this field the slow offset
    (GPS vertical noise ~3 m per fix, so it is noisy - the net can only weight it, not filter it).
    """
    if marker is None:
        marker = obs["marker"]
    marker = np.asarray(marker, float)
    h = obs["heading"]
    ch, sh = np.cos(h), np.sin(h)
    d = marker - obs["gps_pos"]
    v = obs["gps_vel"]
    fwd = d[:, 0] * ch + d[:, 1] * sh
    left = -d[:, 0] * sh + d[:, 1] * ch
    up = marker[:, 2] - obs["baro_alt_agl"]
    vf = v[:, 0] * ch + v[:, 1] * sh
    vl = -v[:, 0] * sh + v[:, 1] * ch
    cols = [fwd / 500, left / 500, up / 200, np.hypot(d[:, 0], d[:, 1]) / 1000,
            vf / 20, vl / 20, v[:, 2] / 10,
            obs["ias"] / 20, obs["bank"], obs["gamma"], ch, sh,
            obs["baro_alt_agl"] / 400, (obs["oat_k"] - 273.15) / 30, obs["gps_age_s"] / 0.4,
            obs["static_pressure_pa"] / 101325.0, obs.get("battery_soc", np.ones_like(h)),
            obs.get("load_factor", np.ones_like(h)) / 2.0, obs.get("ice_detected", np.zeros_like(h)),
            (obs["baro_alt_agl"] - (obs["gps_pos"][:, 2] + v[:, 2] * obs["gps_age_s"])) / 10.0]
    return np.stack(cols, axis=1).astype(np.float32)


# convenience alias matching the plan's ``SensorSuite.to_vector``
SensorSuite.to_vector = staticmethod(to_vector)
