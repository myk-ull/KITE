"""Batched 3-DOF point-mass model of a small electric fixed-wing UAV.

Every quantity is an array with a leading dimension N (one row per parallel environment).

What is modelled (and why), in one place:

* **Point mass, coordinated flight.**  We do not simulate pitch/yaw rotation. The "pilot" (autopilot or RL
  policy) commands a bank angle and a load factor ``n = lift / weight``; the airframe follows those commands
  through first-order lags. This is the classic model used for guidance studies.
* **Air-relative aerodynamics.**  Lift and drag depend on the velocity *relative to the air*,
  ``v_air = v_ground - wind``. The equations of motion are integrated in the ground (inertial) frame, so
  shear, gusts and thermals push the aircraft around physically correctly (e.g. a steady wind just carries
  the aircraft along; an updraft raises it).
* **Lift direction from bank.**  Lift is perpendicular to ``v_air``. With wings level it points "up"
  (world-up projected perpendicular to the airflow). Banking rotates it about the airflow towards the
  right wing: ``cos(bank) * up_perp + sin(bank) * right``. Convention: positive bank = right wing down =
  right turn = course angle *decreases* (course is CCW from east).
* **Angle-of-attack disturbance (gusts).**  The pilot commands a load factor, i.e. a CL; the airframe holds
  its attitude while the *air* moves. When the wind at the aircraft changes (vertical gust, thermal edge,
  turbulence) the relative-wind direction rotates faster than the airframe can pitch, and the wing sees an
  AoA increment.  We integrate it as a first-order "weathervane" state::

      d(dalpha)/dt = dot(d(wind)/dt, lift_dir) / TAS  -  dalpha / tau_pitch        (tau_pitch ~ 0.3 s)

  (an upward gust rotates the airflow *down* relative to the nose -> +AoA), and the wing produces
  ``CL = CL_command + CLalpha * dalpha`` with ``CLalpha = 2 pi AR / (AR + 2)`` (~5 /rad). A steady (even
  sheared-but-constant-at-the-aircraft) wind gives ``dalpha = 0``, so trim, turns and Galilean invariance
  are untouched; a sharp updraft spikes the load factor and can stall a slow aircraft, a downdraft unloads it.
* **Stall.**  A wing can only produce ``CL <= CLmax``. If the actual CL (command + gust) would exceed it the
  wing stalls, and a stall is costly:
  - post-stall lift collapses to ``poststall_cl_frac`` (0.55) x CLmax, drag rises by ``cd_stall`` (0.35);
    the deeper the stall is held (excess CL demand / CLalpha = AoA beyond the stall, up to 0.5 rad) the
    lower the lift (-0.3 x depth) and the higher the drag (+1.2 x depth): flat-plate-like flow;
  - **wing drop**: one wing stalls first, giving an uncommanded roll (random side/rate drawn from the env
    RNG at stall entry; biased towards the lower wing in a banked stall; up to ~3x stronger with ice, whose
    asymmetric accretion/shedding makes it worse) while aileron authority drops to 30 %. A shallow stall
    gives 35 % of that roll rate (easily caught), a deeply held one the full rate (spin entry);
  - **recovery** needs *unloading* (actual CL below ``stall_recover_frac`` (0.65) x CLmax) *and* airspeed
    (IAS at least 0.95 x the 1-g stall speed). Sustained aft stick therefore keeps the wing stalled: the
    aircraft sinks and loses altitude even at full throttle; a stall near the ground can end in a crash.
  Stall happens at a fixed *indicated* airspeed (IAS), i.e. at a higher true airspeed in thin air.
* **Ground effect.**  Near the ground the wing-tip vortices are squashed, reducing induced drag.
* **Icing.**  Ice accretes in super-cooled cloud: it lowers CLmax, raises parasite drag and adds mass.
* **Electric propulsion.**  Thrust falls linearly with airspeed (prop pitch speed), scales with air density,
  sags as the battery discharges, and a cold battery cannot deliver full power. Electrical power follows
  actuator-disc momentum theory: ``P = T (V + v_i) / eta + P_avionics`` with induced velocity
  ``v_i = -V/2 + sqrt(V^2/4 + T / (2 rho A_disc))``. At cruise ``v_i << V`` so ``P ~ T V / eta``; at zero
  airspeed it gives the static (hover-like) power ``T^1.5 / sqrt(2 rho A) / eta`` -> e.g. ~340 W at 24 N
  static vs ~330 W at full throttle and 18 m/s and ~110 W in cruise (no artificial ``max(V, 5)`` floor).
* **Integrator.**  Semi-implicit (symplectic) Euler: update velocity first, then position with the *new*
  velocity. Actuator lags use the exact exponential discretisation so results barely depend on ``dt``.

This module deliberately does not import the weather/atmosphere modules: the caller passes the local air
density, temperature, icing rate and wind vector at the aircraft each step.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

G = 9.80665            # gravitational acceleration [m/s^2]
RHO_SL = 1.225         # ISA sea-level density [kg/m^3] (IAS reference)
_EZ = np.array([0.0, 0.0, 1.0])
_EPS = 1e-9


# ----------------------------------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------------------------------
@dataclass
class AircraftParams:
    """Per-env airframe / propulsion parameters, every field an (N,) array."""

    mass_kg: np.ndarray            # take-off mass (airframe + payload + battery), no ice
    wing_area_m2: np.ndarray       # S
    span_m: np.ndarray             # b
    oswald_e: np.ndarray           # span efficiency factor e
    cd0: np.ndarray                # parasite drag coefficient (clean)
    cl_max: np.ndarray             # max lift coefficient (clean wing)
    cl_min: np.ndarray             # most negative lift coefficient (inverted stall)
    n_max: np.ndarray              # positive load-factor limit [g]
    n_min: np.ndarray              # negative load-factor limit [g]
    bank_max_rad: np.ndarray       # bank-angle limit
    roll_rate_max_rad_s: np.ndarray
    thrust_static_n: np.ndarray    # nominal static thrust at sea level, full battery
    health: np.ndarray             # battery/motor health multiplier on thrust (0.85-1.1)
    v_pitch_mps: np.ndarray        # airspeed at which the prop stops producing thrust
    battery_wh: np.ndarray         # usable battery energy
    soc_start: np.ndarray          # state of charge at reset (0-1)
    prop_eff: np.ndarray           # electrical -> ideal (momentum-theory) power efficiency: motor x prop profile
    avionics_w: np.ndarray         # constant electrical load
    pitot_heater: np.ndarray       # bool: heated pitot tube (prevents pitot icing)
    tau_bank_s: np.ndarray         # bank response time constant
    tau_load_s: np.ndarray         # load-factor response time constant
    tau_throttle_s: np.ndarray     # motor spool time constant
    cd_stall: np.ndarray           # extra drag coefficient while stalled
    poststall_cl_frac: np.ndarray  # lift after stall as a fraction of CLmax
    ice_mass_kg: np.ndarray        # mass added at ice = 1
    ice_clmax_loss: np.ndarray     # CLmax_eff = CLmax * (1 - loss * ice)
    ice_cd0_gain: np.ndarray       # CD0_eff = CD0 * (1 + gain * ice)
    prop_diameter_m: np.ndarray    # propeller diameter (actuator-disc induced velocity / static power)
    stall_recover_frac: np.ndarray # stall ends once actual CL < frac * CLmax_eff (and IAS >= 0.95 Vs)
    wing_drop_rate_rad_s: np.ndarray   # max uncommanded roll rate while stalled (clean wing)
    wing_drop_ice_gain: np.ndarray     # wing-drop rate x (1 + gain * ice): asymmetric ice makes it worse
    stall_roll_authority: np.ndarray   # aileron roll-rate limit multiplier while stalled
    tau_pitch_s: np.ndarray        # how fast the airframe weathervanes into a changed relative wind

    @property
    def n(self) -> int:
        return self.mass_kg.shape[0]

    @property
    def aspect_ratio(self) -> np.ndarray:
        return self.span_m ** 2 / self.wing_area_m2

    @property
    def cl_alpha(self) -> np.ndarray:
        """Finite-wing lift-curve slope [1/rad]: 2 pi AR / (AR + 2) (~5.0 for AR 8)."""
        ar = self.aspect_ratio
        return 2.0 * np.pi * ar / (ar + 2.0)

    @property
    def k_induced(self) -> np.ndarray:
        """Induced-drag factor K = 1 / (pi e AR):  CD_induced = K CL^2."""
        return 1.0 / (np.pi * self.oswald_e * self.aspect_ratio)

    def copy(self) -> "AircraftParams":
        return replace(self, **{f.name: getattr(self, f.name).copy() for f in fields(self)})

    def subset(self, mask) -> "AircraftParams":
        return replace(self, **{f.name: getattr(self, f.name)[mask].copy() for f in fields(self)})

    def assign(self, mask, other: "AircraftParams") -> None:
        """In-place: rows where ``mask`` is True take the values of ``other`` (full-size or mask-sized)."""
        mask = np.asarray(mask, dtype=bool)
        for f in fields(self):
            src = getattr(other, f.name)
            dst = getattr(self, f.name)
            dst[mask] = src[mask] if src.shape[0] == dst.shape[0] else src

    def to_dict(self, i: int) -> dict:
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)[i]
            out[f.name] = bool(v) if f.name == "pitot_heater" else float(v)
        return out


_NOMINAL = dict(
    mass_kg=3.0, wing_area_m2=0.45, span_m=1.9, oswald_e=0.8, cd0=0.040, cl_max=1.3, cl_min=-0.6,
    n_max=4.0, n_min=-1.5, bank_max_rad=np.deg2rad(60.0), roll_rate_max_rad_s=np.deg2rad(120.0),
    thrust_static_n=24.0, health=1.0, v_pitch_mps=35.0, battery_wh=50.0, soc_start=1.0, prop_eff=0.75,
    avionics_w=5.0, pitot_heater=True, tau_bank_s=0.15, tau_load_s=0.2, tau_throttle_s=0.15,
    cd_stall=0.35, poststall_cl_frac=0.55, ice_mass_kg=0.4, ice_clmax_loss=0.35, ice_cd0_gain=1.0,
    prop_diameter_m=0.33, stall_recover_frac=0.65, wing_drop_rate_rad_s=np.deg2rad(60.0),
    wing_drop_ice_gain=2.0, stall_roll_authority=0.3, tau_pitch_s=0.3,
)
BANK_UPSET_MAX = np.deg2rad(85.0)   # a wing drop can roll the aircraft past the commandable bank limit


def nominal_params(n: int, overrides: dict | None = None) -> AircraftParams:
    """Deterministic nominal aircraft (no randomisation) - handy for tests."""
    vals = dict(_NOMINAL)
    if overrides:
        vals.update(overrides)
    return _build(n, vals)


def sample_aircraft_params(rng: np.random.Generator, n: int, overrides: dict | None = None) -> AircraftParams:
    """Randomise the airframe per env (payload, drag, battery/motor health, start SoC, pitot heater).

    ``overrides`` maps field name -> scalar applied to all envs (after sampling).
    """
    vals = dict(_NOMINAL)
    vals["mass_kg"] = rng.uniform(2.6, 3.6, n)                 # payload variation
    vals["cd0"] = 0.040 * rng.uniform(0.9, 1.2, n)              # build quality / payload pods
    vals["health"] = rng.uniform(0.85, 1.1, n)                  # battery + motor health
    vals["soc_start"] = rng.uniform(0.6, 1.0, n)
    vals["pitot_heater"] = rng.random(n) < 0.5
    if overrides:
        vals.update(overrides)
    return _build(n, vals)


def _build(n: int, vals: dict) -> AircraftParams:
    kw = {}
    for f in fields(AircraftParams):
        v = vals[f.name]
        dtype = bool if f.name == "pitot_heater" else float
        kw[f.name] = np.broadcast_to(np.asarray(v, dtype=dtype), (n,)).copy()
    return AircraftParams(**kw)


# ----------------------------------------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------------------------------------
@dataclass
class AircraftState:
    """Batched aircraft state. Integrated states first, then derived quantities (refreshed by ``step``)."""

    pos: np.ndarray          # (N,3) ENU position, z = height above ground [m]
    vel: np.ndarray          # (N,3) ground (inertial) velocity [m/s]
    bank: np.ndarray         # (N,) actual bank angle [rad], positive = right wing down
    load_cmd: np.ndarray     # (N,) lagged load-factor command the airframe is trying to pull [g]
    throttle: np.ndarray     # (N,) actual motor throttle 0..1 (after spool lag)
    soc: np.ndarray          # (N,) battery state of charge 0..1
    ice: np.ndarray          # (N,) airframe ice accretion 0..1
    stalled: np.ndarray      # (N,) bool
    air_heading: np.ndarray  # (N,) direction the nose points (horizontal v_air) [rad, CCW from east]
    # ---- derived (diagnostics / sensors) ----
    v_air: np.ndarray        # (N,3) air-relative velocity
    tas: np.ndarray          # true airspeed |v_air|
    ias: np.ndarray          # indicated airspeed = TAS * sqrt(rho / 1.225)
    cl: np.ndarray           # lift coefficient actually produced ("alpha proxy")
    load_factor: np.ndarray  # achieved load factor L / W  [g]
    thrust: np.ndarray       # [N]
    drag: np.ndarray         # [N]
    power_w: np.ndarray      # electrical power draw [W]
    stall_events: np.ndarray  # (N,) int, number of stall entries since reset
    # ---- gust angle-of-attack + stall dynamics ----
    dalpha: np.ndarray       # (N,) AoA increment from relative-wind rotation (gusts) [rad]
    wind_prev: np.ndarray    # (N,3) wind at the aircraft on the previous step (for d(wind)/dt)
    wind_valid: np.ndarray   # (N,) bool: wind_prev is meaningful (False right after init -> no kick)
    wing_drop: np.ndarray    # (N,) signed uncommanded roll rate of the current stall [rad/s] (0 if none)
    cl_demand: np.ndarray    # (N,) CL the wing is asked for = command + CLalpha * dalpha (before stall cap)
    stall_depth: np.ndarray  # (N,) how far past the stall AoA the wing is held [rad] (0 when not stalled)

    @property
    def n(self) -> int:
        return self.pos.shape[0]

    @property
    def groundspeed(self) -> np.ndarray:
        return np.hypot(self.vel[:, 0], self.vel[:, 1])

    @property
    def course(self) -> np.ndarray:
        """Ground-track angle atan2(vy, vx), CCW from east."""
        return np.arctan2(self.vel[:, 1], self.vel[:, 0])

    @property
    def gamma(self) -> np.ndarray:
        """Inertial flight-path angle (climb angle over the ground)."""
        return np.arctan2(self.vel[:, 2], np.maximum(self.groundspeed, 1e-6))

    def copy(self) -> "AircraftState":
        return replace(self, **{f.name: getattr(self, f.name).copy() for f in fields(self)})

    def assign(self, mask, other: "AircraftState") -> None:
        """In-place: rows where ``mask`` is True take the values of ``other`` (full-size or mask-sized)."""
        mask = np.asarray(mask, dtype=bool)
        for f in fields(self):
            src = getattr(other, f.name)
            dst = getattr(self, f.name)
            dst[mask] = src[mask] if src.shape[0] == dst.shape[0] else src


def init_state(params: AircraftParams, pos, vel, wind=None, rho=None, throttle=0.4) -> AircraftState:
    """Create a wings-level 1-g state at ``pos``/``vel`` (ground velocity). ``wind``/``rho`` only seed the
    derived airspeeds (defaults: calm, sea level)."""
    n = params.n
    pos = np.array(np.broadcast_to(pos, (n, 3)), dtype=float)
    vel = np.array(np.broadcast_to(vel, (n, 3)), dtype=float)
    wind = np.zeros((n, 3)) if wind is None else np.broadcast_to(wind, (n, 3))
    rho = np.full(n, RHO_SL) if rho is None else np.broadcast_to(np.asarray(rho, float), (n,))
    v_air = vel - wind
    tas = np.linalg.norm(v_air, axis=1)
    z = np.zeros(n)
    return AircraftState(
        pos=pos, vel=vel, bank=z.copy(), load_cmd=np.ones(n),
        throttle=np.broadcast_to(np.asarray(throttle, float), (n,)).copy(),
        soc=params.soc_start.copy(), ice=z.copy(), stalled=np.zeros(n, bool),
        air_heading=np.arctan2(v_air[:, 1], v_air[:, 0]),
        v_air=v_air.copy(), tas=tas, ias=tas * np.sqrt(rho / RHO_SL), cl=z.copy(), load_factor=np.ones(n),
        thrust=z.copy(), drag=z.copy(), power_w=z.copy(), stall_events=np.zeros(n, dtype=np.int64),
        dalpha=z.copy(), wind_prev=np.array(wind, dtype=float), wind_valid=np.zeros(n, bool),
        wing_drop=z.copy(), cl_demand=z.copy(), stall_depth=z.copy(),
    )


# ----------------------------------------------------------------------------------------------------------
# Physics step
# ----------------------------------------------------------------------------------------------------------
def _lag(x, target, dt, tau):
    """Exact discretisation of a first-order lag  dx/dt = (target - x) / tau."""
    return x + (target - x) * (1.0 - np.exp(-dt / tau))


def clip_action(action: np.ndarray, params: AircraftParams) -> np.ndarray:
    """Clip a raw action (N,3) = [bank_cmd rad, load_factor_cmd g, throttle 0..1] to the airframe limits."""
    a = np.nan_to_num(np.asarray(action, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.empty_like(a)
    out[:, 0] = np.clip(a[:, 0], -params.bank_max_rad, params.bank_max_rad)
    out[:, 1] = np.clip(a[:, 1], params.n_min, params.n_max)
    out[:, 2] = np.clip(a[:, 2], 0.0, 1.0)
    return out


def step(state: AircraftState, params: AircraftParams, action: np.ndarray, wind: np.ndarray,
         rho: np.ndarray, temp_k: np.ndarray, icing_rate: np.ndarray | float = 0.0,
         dt: float = 0.01, rng: np.random.Generator | None = None) -> AircraftState:
    """Advance all aircraft by ``dt`` seconds (in place; also returns ``state``).

    Args:
        action: (N,3) [bank_cmd rad, load_factor_cmd g, throttle_cmd 0..1]; clipped to limits.
        wind: (N,3) total wind vector at the aircraft (blowing TOWARD), m/s.
        rho: (N,) air density at the aircraft [kg/m^3].
        temp_k: (N,) outside air temperature [K] (battery assumed at air temperature).
        icing_rate: (N,) or scalar ice accretion rate [fraction/s] (0 outside icing conditions).
        dt: physics time step [s] (0.01 nominal).
        rng: random generator for the wing-drop side/strength drawn at each stall entry (the env passes its
            own seeded stream). None -> deterministic: the lower wing drops at 65 % of the maximum rate.
    """
    p = params
    n = state.n
    act = clip_action(action, p)
    rho = np.broadcast_to(np.asarray(rho, dtype=float), (n,))
    temp_k = np.broadcast_to(np.asarray(temp_k, dtype=float), (n,))
    icing_rate = np.broadcast_to(np.asarray(icing_rate, dtype=float), (n,))
    wind = np.broadcast_to(np.asarray(wind, dtype=float), (n, 3))

    # --- 1. actuator / airframe response -----------------------------------------------------------------
    # Bank: first-order lag towards the command, but never faster than the roll-rate limit. Ailerons are
    # much less effective in a stall (roll-rate limit x stall_roll_authority), and a stalled wing drops:
    # an uncommanded roll the ailerons may not be able to stop (``state.wing_drop``, set at stall entry).
    roll_lim = p.roll_rate_max_rad_s * np.where(state.stalled, p.stall_roll_authority, 1.0) * dt
    d_bank = (act[:, 0] - state.bank) * (1.0 - np.exp(-dt / p.tau_bank_s))
    upset = state.wing_drop * np.clip(0.35 + state.stall_depth / 0.2, 0.0, 1.0)   # shallow stall: gentle
    bank = state.bank + np.clip(d_bank, -roll_lim, roll_lim) + upset * dt
    state.bank = np.clip(bank, -BANK_UPSET_MAX, BANK_UPSET_MAX)
    state.load_cmd = _lag(state.load_cmd, act[:, 1], dt, p.tau_load_s)
    state.throttle = _lag(state.throttle, act[:, 2], dt, p.tau_throttle_s)

    # --- 2. icing: accretes in super-cooled cloud, slowly melts in above-freezing air -------------------
    melt = np.where((icing_rate <= 0.0) & (temp_k > 274.15), 0.02, 0.0)
    state.ice = np.clip(state.ice + (icing_rate - melt) * dt, 0.0, 1.0)
    mass = p.mass_kg + p.ice_mass_kg * state.ice
    weight = mass * G
    cl_max_eff = p.cl_max * (1.0 - p.ice_clmax_loss * state.ice)
    cl_min_eff = p.cl_min * (1.0 - p.ice_clmax_loss * state.ice)
    cd0_eff = p.cd0 * (1.0 + p.ice_cd0_gain * state.ice)

    # --- 3. air-relative velocity and the wind axes --------------------------------------------------------
    v_air = state.vel - wind
    tas = np.sqrt(np.einsum("ij,ij->i", v_air, v_air))
    v_h = np.hypot(v_air[:, 0], v_air[:, 1])
    state.air_heading = np.where(v_h > 0.5, np.arctan2(v_air[:, 1], v_air[:, 0]), state.air_heading)
    hdg = np.stack([np.cos(state.air_heading), np.sin(state.air_heading), np.zeros(n)], axis=1)
    # x_w: unit vector along the airflow (fallback: nose direction when nearly stopped relative to the air)
    x_w = np.where((tas > 0.5)[:, None], v_air / np.maximum(tas, _EPS)[:, None], hdg)
    # up_perp: world-up with its along-airflow part removed -> "pilot's head" direction for wings level.
    # In a near-vertical climb/dive this vanishes; then use the nose heading (dive) / its opposite (climb).
    up_raw = _EZ[None, :] - x_w[:, 2:3] * x_w
    up_norm = np.linalg.norm(up_raw, axis=1)
    fb = -np.sign(x_w[:, 2:3] + _EPS) * hdg
    fb = fb - np.einsum("ij,ij->i", fb, x_w)[:, None] * x_w
    fb_norm = np.linalg.norm(fb, axis=1)
    use_fb = up_norm < 0.05
    up_perp = np.where(use_fb[:, None], fb / np.maximum(fb_norm, _EPS)[:, None],
                       up_raw / np.maximum(up_norm, _EPS)[:, None])
    right = np.cross(x_w, up_perp)                                   # right-wing direction
    lift_dir = np.cos(state.bank)[:, None] * up_perp + np.sin(state.bank)[:, None] * right

    # --- 4. gust angle of attack ----------------------------------------------------------------------
    # A change of wind at the aircraft rotates the relative wind by d(wind).lift_dir / V (an updraft tilts it
    # downwards relative to the nose -> more AoA). The airframe weathervanes back with tau_pitch.
    dw = np.where(state.wind_valid[:, None], wind - state.wind_prev, 0.0)
    kick = np.einsum("ij,ij->i", dw, lift_dir) / np.maximum(tas, 5.0)
    state.dalpha = np.clip(state.dalpha * np.exp(-dt / p.tau_pitch_s) + kick, -0.35, 0.35)
    state.wind_prev = wind.copy()
    state.wind_valid = np.ones(n, bool)

    # --- 5. lift, stall --------------------------------------------------------------------------------
    qS = 0.5 * rho * tas ** 2 * p.wing_area_m2                       # dynamic pressure x wing area
    qS_safe = np.maximum(qS, 1e-6)
    cl_cmd = np.clip(state.load_cmd * weight / qS_safe, -50.0, 50.0)  # keep finite near zero airspeed
    cl_demand = cl_cmd + p.cl_alpha * state.dalpha                    # what the wing is actually asked for
    cl_1g = np.minimum(weight / qS_safe, 50.0)                        # 1-g CL at this airspeed (IAS check)
    # Stall hysteresis: enter when the actual CL would exceed the limit; recover only after unloading below
    # stall_recover_frac of it AND with flying speed (IAS >= 0.95 Vs_1g  <=>  CL_1g <= CLmax / 0.95^2).
    enter = (cl_demand > cl_max_eff) | (cl_demand < cl_min_eff)
    recover = ((cl_demand < p.stall_recover_frac * cl_max_eff) & (cl_demand > p.stall_recover_frac * cl_min_eff)
               & (cl_1g <= cl_max_eff / 0.9025))
    new_stall = enter & ~state.stalled
    state.stall_events = state.stall_events + new_stall
    state.stalled = np.where(state.stalled, ~recover, enter)
    # wing drop: side and strength drawn at stall entry (lower wing favoured in a banked stall, ice -> worse)
    if new_stall.any():
        if rng is not None:
            u_side, u_mag = rng.random(n), rng.random(n)
        else:
            u_side, u_mag = np.where(state.bank >= 0.0, 0.0, 1.0), np.full(n, 0.5)
        p_right = 0.5 + 0.35 * np.clip(state.bank / 0.5, -1.0, 1.0)
        side = np.where(u_side < p_right, 1.0, -1.0)                   # +1: right wing drops (bank increases)
        rate = p.wing_drop_rate_rad_s * (0.3 + 0.7 * u_mag) * (1.0 + p.wing_drop_ice_gain * state.ice)
        state.wing_drop = np.where(new_stall, side * rate, state.wing_drop)
    state.wing_drop = np.where(state.stalled, state.wing_drop, 0.0)
    # Stall depth: how far past the stall AoA the wing is being held (rad), from the excess CL demand.
    # Deeper = less lift, much more drag (flat-plate-like flow) and a fully developed wing drop (spin entry);
    # a shallow gust stall only rolls the aircraft gently and is easy to recover from.
    excess = np.maximum(cl_demand - cl_max_eff, cl_min_eff - cl_demand)
    depth = np.where(state.stalled, np.clip(excess / p.cl_alpha, 0.0, 0.5), 0.0)
    state.stall_depth = depth
    frac = np.where(state.stalled, p.poststall_cl_frac - 0.3 * depth, 1.0)
    cl = np.clip(cl_demand, frac * cl_min_eff, frac * cl_max_eff)
    lift = cl * qS

    # --- 6. drag: parasite + induced (reduced by ground effect) + stall drag ----------------------------
    h = np.maximum(state.pos[:, 2], 0.0)
    r = (16.0 * h / p.span_m) ** 2
    k_ge = r / (1.0 + r)                                              # 0 on the ground -> 1 high up
    cd = cd0_eff + k_ge * p.k_induced * cl ** 2 + np.where(state.stalled, p.cd_stall + 1.2 * depth, 0.0)
    drag = cd * qS

    # --- 7. thrust: electric motor + fixed-pitch prop --------------------------------------------------
    temp_c = temp_k - 273.15
    cold_factor = np.clip(1.0 - 0.012 * (15.0 - temp_c), 0.65, 1.0)  # cold Li-ion delivers less power
    battery_factor = (0.85 + 0.15 * state.soc) * p.health * (state.soc > 0.0)   # voltage sag
    prop_factor = np.maximum(1.0 - tas / p.v_pitch_mps, 0.0)          # prop unloads with airspeed
    thrust = (p.thrust_static_n * prop_factor * (rho / RHO_SL) * state.throttle
              * battery_factor * cold_factor)

    # --- 8. equations of motion (semi-implicit Euler) ------------------------------------------------
    force = lift[:, None] * lift_dir + (thrust - drag)[:, None] * x_w
    acc = force / mass[:, None]
    acc[:, 2] -= G
    state.vel = state.vel + acc * dt
    state.pos = state.pos + state.vel * dt

    # --- 9. battery: momentum-theory propulsive power / efficiency + avionics -----------------------
    disc = 0.25 * np.pi * p.prop_diameter_m ** 2
    v_ind = -0.5 * tas + np.sqrt(0.25 * tas ** 2 + thrust / (2.0 * np.maximum(rho, 0.05) * disc))
    power = thrust * (tas + v_ind) / p.prop_eff + p.avionics_w
    state.soc = np.clip(state.soc - power * dt / (p.battery_wh * 3600.0), 0.0, 1.0)

    # --- 10. derived quantities (with the updated velocity) ------------------------------------------
    state.v_air = state.vel - wind
    state.tas = np.linalg.norm(state.v_air, axis=1)
    state.ias = state.tas * np.sqrt(rho / RHO_SL)
    state.cl = cl
    state.cl_demand = cl_demand
    state.load_factor = lift / weight
    state.thrust = thrust
    state.drag = drag
    state.power_w = power
    return state


def stall_speed_ias(params: AircraftParams, ice=0.0, load_factor=1.0) -> np.ndarray:
    """Indicated stall speed sqrt(2 n W / (rho0 S CLmax_eff)) - independent of altitude/temperature."""
    mass = params.mass_kg + params.ice_mass_kg * ice
    cl_max_eff = params.cl_max * (1.0 - params.ice_clmax_loss * ice)
    return np.sqrt(2.0 * load_factor * mass * G / (RHO_SL * params.wing_area_m2 * cl_max_eff))
