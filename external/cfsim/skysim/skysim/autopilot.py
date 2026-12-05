"""Classical waypoint autopilot that flies to the marker using ONLY sensor readings (``sensors.py`` obs).

Structure (all batched over N envs):

1. **State estimation** (what a real flight controller does before it can steer):
   * GPS latency compensation: extrapolate the (old) fix forward with its velocity by ``gps_age_s``.
   * Altitude fusion: barometric altitude is smooth but biased (QNH setting error, non-standard
     temperature); GPS altitude is unbiased but noisy. A slow complementary filter estimates the baro bias
     against GPS, giving a smooth *and* unbiased height.
   * Air data: density from measured static pressure and OAT (ideal gas). While the pitot works we
     continually estimate the wind (GPS velocity minus air velocity along the heading). If the pitot
     blocks (reads ~0 while GPS says we are moving) we switch to **synthetic airspeed** = |GPS velocity -
     wind estimate| - a real autopilot feature.
2. **Lateral guidance** - steer the *ground course* (from GPS) to the marker bearing, so wind crab angle
   comes for free. ``bank_cmd = -k * wrap(course_des - course)`` (positive bank turns right = course
   decreases). Two refinements prevent the classic failure of circling the marker forever:
   * if the marker lies *inside* the turning circle we would fly, roll wings level and extend outward until
     it is reachable, then turn in;
   * if the marker is too high/low to reach on a sensible glide path, enter a **loiter** (spiral) around
     it at a radius well above the turning radius, climbing/descending until the height works out.
   A geofence turns the aircraft back towards the arena centre before it leaves the 1 km box.
3. **Vertical guidance** - fly a flight-path angle ``gamma_des`` that points at the marker (glide slope,
   clipped), never descending into the terrain floor. Converted to a load-factor command from the
   point-mass equation  ``V dgamma/dt = g (n cos(bank) - cos(gamma))``.
4. **Speed** - throttle holds indicated airspeed (PI + climb feed-forward); climbs are traded off when
   speed decays (energy priority to airspeed).
5. **Stall protection** - the stall speed is *estimated in flight* from what the autopilot can know:
   the airframe's type data (nominal mass, wing area, CLmax, how ice degrades them - flight-manual
   numbers), an **ice estimate** integrated from the ice-detector sensor (assumed accretion rate while the
   probe reports icing; melts in above-freezing OAT), and the **accelerometer load factor**.
   ``Vs_1g = sqrt(2 m g / (rho0 S CLmax_eff))``; the estimated wing loading ``CL/CLmax ~ n (Vs_1g/IAS)^2``
   is an AoA proxy. Commands keep a margin: load factor <= 0.85 (IAS/Vs_1g)^2 minus any measured gust load
   (accelerometer above the command), bank limited so 1/cos(bank) fits that, target speeds >= 1.5 Vs.
   Below 1.3 Vs_1g: roll wings level, unload, full throttle. Uses sensor obs only - never truth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.80665
RHO_SL = 1.225
R_DRY = 287.058


@dataclass
class AutopilotGains:
    # speeds
    v_cruise_ias: float = 18.0          # target indicated airspeed [m/s]
    v_approach_ias: float = 15.0        # slower near the marker -> tighter turns
    approach_dist_m: float = 150.0
    k_headwind: float = 0.6             # extra airspeed per m/s of headwind (speed-to-fly into wind)
    k_wind_approach: float = 0.5        # extra approach airspeed per m/s of wind (any direction)
    v_max_ias: float = 23.0
    # lateral
    k_course: float = 1.2               # bank [rad] per rad of course error
    bank_max_rad: float = np.deg2rad(45.0)
    plan_bank_rad: float = np.deg2rad(35.0)   # bank assumed when planning turn radii (margin < bank_max)
    extend_enter: float = 1.05          # marker closer than this x R to the turn centre -> extend
    extend_exit: float = 1.35
    extend_min_err_rad: float = np.deg2rad(12.0)   # marker almost dead ahead -> keep steering, never extend
    # loiter (altitude-gain/loss spiral)
    loiter_radius_m: float = 90.0
    loiter_k: float = 2.0               # vector-field convergence gain
    loiter_enter_slope_rad: float = np.deg2rad(11.0)
    loiter_exit_slope_rad: float = np.deg2rad(6.0)
    loiter_dz_free_m: float = 6.0       # never loiter for height errors smaller than this
    k_loiter_alt: float = 0.05          # gamma per metre of height error while loitering
    # vertical
    gamma_climb_max_rad: float = np.deg2rad(12.0)
    gamma_desc_max_rad: float = np.deg2rad(10.0)
    k_gamma: float = 1.5                # 1/s, flight-path-angle loop bandwidth
    min_horiz_dist_m: float = 15.0      # floor on distance in glide-slope atan (avoid singular slope)
    n_cmd_min: float = 0.0
    n_cmd_max: float = 2.5
    floor_agl_m: float = 25.0           # terrain floor
    k_floor: float = 0.02               # rad of allowed descent per metre above the floor
    k_energy: float = 0.04              # rad of climb given up per m/s of airspeed deficit
    # speed / throttle
    thr_trim: float = 0.35
    k_thr_p: float = 0.08
    k_thr_i: float = 0.03
    k_thr_climb: float = 2.5            # throttle per unit sin(gamma_des)
    thr_i_lim: float = 0.6
    # stall protection (adaptive stall-speed estimate from type data + sensors)
    mass_nominal_kg: float = 3.0        # type data (flight manual): nominal take-off mass
    wing_area_m2: float = 0.45
    cl_max: float = 1.3
    ice_mass_kg: float = 0.4            # type data: mass of a full ice load
    ice_clmax_loss: float = 0.35        # type data: CLmax lost with a full ice load
    ice_rate_assumed: float = 0.015     # ice accretion [1/s] assumed while the ice detector trips (moderate)
    ice_melt_rate: float = 0.02         # ice shed [1/s] assumed in above-freezing air (OAT > +1 C)
    nz_tau_s: float = 0.3               # accelerometer load-factor filter
    pitot_check_mps: float = 4.0        # pitot reads this much below GPS-minus-wind airspeed ...
    pitot_check_s: float = 0.5          # ... for this long (with icing detected) -> treat as blocked
    stall_margin: float = 1.3           # protection starts below this x Vs_1g
    cl_margin: float = 0.85             # commanded CL kept below this fraction of CLmax
    v_cruise_min_vs: float = 1.6        # cruise target >= this x Vs_1g (iced wing -> fly faster)
    v_approach_min_vs: float = 1.5
    k_turb_speed: float = 1.5           # extra target speed [x Vs_1g] per g RMS of measured turbulence (accel.)
    k_turb_floor: float = 20.0          # extra terrain floor [m] per g RMS of turbulence (max +15 m)
    turb_tau_s: float = 3.0
    stall_warn_dn: float = 0.35         # lift deficit (commanded - measured g) that signals a stall ...
    stall_warn_vs: float = 1.5          # ... when IAS is below this x Vs_1g
    # estimation
    gps_extrapolate: bool = True
    alt_fuse_tau_s: float = 5.0
    wind_tau_s: float = 8.0
    # geofence
    arena_half_m: float = 500.0
    geofence_margin_m: float = 60.0
    geofence_lookahead_s: float = 3.0


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class Autopilot:
    """Batched autopilot with internal estimator state. Call ``reset(mask)`` on episode reset."""

    def __init__(self, n: int, gains: AutopilotGains | None = None):
        self.n = n
        self.g = gains or AutopilotGains()
        self.init = np.zeros(n, bool)
        self.baro_bias = np.zeros(n)
        self.wind = np.zeros((n, 2))
        self.thr_i = np.zeros(n)
        self.loiter = np.zeros(n, bool)
        self.loiter_dir = np.ones(n)       # +1 CCW (left turns), -1 CW
        self.extend = np.zeros(n, bool)
        self.pitot_bad = np.zeros(n, bool)
        self.ice_est = np.zeros(n)         # estimated airframe ice 0..1 (from the ice detector)
        self.pitot_sus_t = np.zeros(n)
        self.nz_f = np.ones(n)             # filtered accelerometer load factor
        self.n_cmd_prev = np.ones(n)
        self.n_cmd_lag = np.ones(n)        # command lagged like the airframe responds (for the stall warning)
        self.turb_var = np.zeros(n)        # mean-square accelerometer deviation (turbulence intensity)
        self.debug: dict = {}

    def reset(self, mask=None) -> None:
        m = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        self.init[m] = False
        self.baro_bias[m] = 0.0
        self.wind[m] = 0.0
        self.thr_i[m] = 0.0
        self.loiter[m] = False
        self.extend[m] = False
        self.pitot_bad[m] = False
        self.ice_est[m] = 0.0
        self.pitot_sus_t[m] = 0.0
        self.nz_f[m] = 1.0
        self.n_cmd_prev[m] = 1.0
        self.n_cmd_lag[m] = 1.0
        self.turb_var[m] = 0.0

    # --------------------------------------------------------------------------------------------------
    def act(self, obs: dict, dt: float, marker=None) -> np.ndarray:
        """Return action (N,3) = [bank_cmd, load_factor_cmd, throttle] from sensor obs."""
        g = self.g
        n = self.n
        marker = np.asarray(obs["marker"] if marker is None else marker, float)

        # ---------- 1. state estimation ----------
        gps_v = obs["gps_vel"]
        age = obs["gps_age_s"] if g.gps_extrapolate else np.zeros(n)
        pos = obs["gps_pos"] + gps_v * age[:, None]          # latency-compensated position
        gs = np.hypot(gps_v[:, 0], gps_v[:, 1])
        speed = np.maximum(np.linalg.norm(gps_v, axis=1), 1.0)
        bank_m = obs["bank"]

        # altitude: baro corrected by a slowly-estimated bias vs. GPS
        bias_meas = obs["baro_alt_agl"] - pos[:, 2]
        a = 1.0 - np.exp(-dt / g.alt_fuse_tau_s)
        self.baro_bias = np.where(self.init, self.baro_bias + a * (bias_meas - self.baro_bias), bias_meas)
        alt = obs["baro_alt_agl"] - self.baro_bias

        # ice estimate from the ice detector (needed by the pitot check and the stall-speed estimate)
        det = np.asarray(obs.get("ice_detected", np.zeros(n)), float) > 0.5
        warm = obs["oat_k"] > 274.15
        self.ice_est = np.clip(self.ice_est + dt * np.where(det, g.ice_rate_assumed,
                                                            np.where(warm, -g.ice_melt_rate, 0.0)), 0.0, 1.0)

        # air data
        rho_est = np.clip(obs["static_pressure_pa"] / (R_DRY * np.maximum(obs["oat_k"], 150.0)), 0.3, 2.0)
        dens = np.sqrt(RHO_SL / rho_est)                      # TAS / IAS
        ias_meas = obs["ias"]
        # Pitot health: blocked if it reads ~0 while GPS says we move, or - once icing has been detected
        # (a pitot can only ice in icing conditions, so gusts never trigger this) - if it reads well below
        # the GPS-minus-wind airspeed for 0.5 s (a freezing tube leaks down slowly; catch it early).
        v_syn0 = gps_v.copy()
        v_syn0[:, :2] -= self.wind
        ias_syn0 = np.linalg.norm(v_syn0, axis=1) / dens
        suspect = self.init & (det | (self.ice_est > 0.005)) & (ias_syn0 - ias_meas > g.pitot_check_mps)
        self.pitot_sus_t = np.where(suspect, self.pitot_sus_t + dt, 0.0)
        enter_bad = ((ias_meas < 5.0) & (speed > 8.0)) | (self.pitot_sus_t >= g.pitot_check_s)
        exit_bad = (ias_meas >= 8.0) & (np.abs(ias_syn0 - ias_meas) < 2.5)
        self.pitot_bad = np.where(self.pitot_bad, ~exit_bad, enter_bad)
        hdg = obs["heading"]
        tas_meas = ias_meas * dens
        tas_h = np.sqrt(np.maximum(tas_meas ** 2 - gps_v[:, 2] ** 2, 0.0))
        w_meas = gps_v[:, :2] - tas_h[:, None] * np.stack([np.cos(hdg), np.sin(hdg)], axis=1)
        aw = 1.0 - np.exp(-dt / g.wind_tau_s)
        upd = self.init & ~self.pitot_bad
        self.wind = np.where(upd[:, None], self.wind + aw * (w_meas - self.wind),
                             np.where(self.init[:, None], self.wind, 0.0))
        v_air_est = gps_v.copy()
        v_air_est[:, :2] -= self.wind
        ias_syn = np.linalg.norm(v_air_est, axis=1) / dens
        ias = np.where(self.pitot_bad, ias_syn, ias_meas)
        tas = ias * dens
        self.init[:] = True
        # course: GPS course extrapolated by the turn rate implied by bank (coordinated turn rate is
        # g tan(bank) / TAS - air-relative; using ground speed over-/under-predicts it in wind)
        turn_rate = -G * np.tan(np.clip(bank_m, -1.2, 1.2)) / np.maximum(tas, 5.0)
        course = _wrap(np.arctan2(gps_v[:, 1], gps_v[:, 0]) + turn_rate * age)

        # stall-speed estimate: ice estimate (above), load factor from the accelerometer
        nz_meas = np.asarray(obs.get("load_factor", self.n_cmd_prev), float)
        self.nz_f = self.nz_f + (1.0 - np.exp(-dt / g.nz_tau_s)) * (nz_meas - self.nz_f)
        self.n_cmd_lag = self.n_cmd_lag + (1.0 - np.exp(-dt / g.nz_tau_s)) * (self.n_cmd_prev - self.n_cmd_lag)
        # turbulence intensity: RMS of the accelerometer about what we commanded (minus sensor noise ~0.05 g)
        self.turb_var = self.turb_var + (1.0 - np.exp(-dt / g.turb_tau_s)) * (
            (nz_meas - self.n_cmd_lag) ** 2 - self.turb_var)
        turb = np.sqrt(np.maximum(self.turb_var - 0.07 ** 2, 0.0))
        mass_est = g.mass_nominal_kg + g.ice_mass_kg * self.ice_est
        clmax_est = g.cl_max * (1.0 - g.ice_clmax_loss * self.ice_est)
        vs1 = np.sqrt(2.0 * mass_est * G / (RHO_SL * g.wing_area_m2 * clmax_est))

        # ---------- 2. geometry ----------
        dxy = marker[:, :2] - pos[:, :2]
        d_h = np.hypot(dxy[:, 0], dxy[:, 1])
        dz = marker[:, 2] - alt
        bearing = np.arctan2(dxy[:, 1], dxy[:, 0])
        wind_spd = np.hypot(self.wind[:, 0], self.wind[:, 1])
        v_gmax = tas + wind_spd                                # worst-case ground speed in a turn
        r_turn = v_gmax ** 2 / (G * np.tan(g.plan_bank_rad))

        # ---------- 3. mode logic ----------
        r_loit = np.maximum(g.loiter_radius_m, 2.2 * r_turn)
        lim = np.maximum(g.arena_half_m - r_loit - 30.0, 0.0)
        centre = np.clip(marker[:, :2], -lim[:, None], lim[:, None])
        rel_c = pos[:, :2] - centre
        d_c = np.maximum(np.hypot(rel_c[:, 0], rel_c[:, 1]), 1e-3)
        adz = np.abs(dz)
        enter = (~self.loiter & (d_h < 1.5 * r_loit)
                 & (adz - g.loiter_dz_free_m > np.tan(g.loiter_enter_slope_rad) * d_h))
        exit_ = self.loiter & (adz < np.maximum(np.tan(g.loiter_exit_slope_rad) * d_c, 4.0))
        # orbit sense: keep the current sense of rotation about the centre
        ang_mom = rel_c[:, 0] * gps_v[:, 1] - rel_c[:, 1] * gps_v[:, 0]
        self.loiter_dir = np.where(enter, np.where(ang_mom >= 0, 1.0, -1.0), self.loiter_dir)
        self.loiter = (self.loiter | enter) & ~exit_

        # direct-to-marker course, with "extend" when the marker is inside our turning circle
        err_direct = _wrap(bearing - course)
        side = np.where(err_direct >= 0, 1.0, -1.0)            # +1: left turn needed
        n_left = np.stack([-np.sin(course), np.cos(course)], axis=1)
        # Radius of the turn we would fly NOW: from the current air/ground speed. (The worst-case
        # tas+wind radius used for loiter planning is far too pessimistic here: in a strong crosswind
        # it put markers a few metres off the track "inside the circle" and the aircraft flew wings
        # level past them, then kept extending downwind for tens of seconds.)
        r_ext = np.maximum(tas, gs) ** 2 / (G * np.tan(g.plan_bank_rad))
        tc = pos[:, :2] + (side * r_ext)[:, None] * n_left
        d_tc = np.hypot(marker[:, 0] - tc[:, 0], marker[:, 1] - tc[:, 1])
        ext_on = (d_tc < g.extend_enter * r_ext) & (np.abs(err_direct) > g.extend_min_err_rad)
        ext_off = d_tc > g.extend_exit * r_ext
        self.extend = np.where(self.extend, ~ext_off, ext_on) & ~self.loiter

        # loiter vector field: tangent course + convergence towards the circle
        theta = np.arctan2(rel_c[:, 1], rel_c[:, 0])
        lam = self.loiter_dir
        course_loit = theta + lam * (np.pi / 2 + np.arctan(g.loiter_k * (d_c - r_loit) / r_loit))
        course_des = np.where(self.loiter, course_loit, bearing)

        # geofence: if we will soon be near the edge and heading out, turn back to the arena centre
        pred = pos[:, :2] + gps_v[:, :2] * g.geofence_lookahead_s
        edge = g.arena_half_m - g.geofence_margin_m
        fence = np.any(np.abs(pred) > edge, axis=1) & np.any(np.abs(pos[:, :2]) > edge - 80.0, axis=1)
        outward = (pos[:, 0] * gps_v[:, 0] + pos[:, 1] * gps_v[:, 1]) > 0
        final = (d_h < 60.0) & ~self.loiter & (np.abs(err_direct) < 0.5)
        fence &= outward & ~final                                # don't abort a final approach
        course_des = np.where(fence, np.arctan2(-pos[:, 1], -pos[:, 0]), course_des)

        # ---------- 4. lateral control ----------
        err = _wrap(course_des - course)
        bank = -g.k_course * err
        ff = -lam * np.arctan(gs ** 2 / (G * r_loit))         # steady orbit bank (CCW = left = negative)
        bank = np.where(self.loiter & ~fence, bank + ff, bank)
        bank = np.where(self.extend & ~fence, 0.0, bank)
        bank = np.clip(bank, -g.bank_max_rad, g.bank_max_rad)

        # ---------- 5. vertical guidance ----------
        gamma_direct = np.arctan2(dz, np.maximum(d_h, g.min_horiz_dist_m))
        gamma_loit = g.k_loiter_alt * dz
        gamma_des = np.where(self.loiter, gamma_loit, gamma_direct)
        gamma_des = np.clip(gamma_des, -g.gamma_desc_max_rad, g.gamma_climb_max_rad)
        near = (d_h < g.approach_dist_m) & ~self.loiter
        # into a headwind fly faster (otherwise ground speed collapses); slow down for the final approach
        u_brg = np.stack([np.cos(bearing), np.sin(bearing)], axis=1)
        headwind = np.maximum(-np.einsum("ij,ij->i", self.wind, u_brg), 0.0)
        v_cruise = np.minimum(g.v_cruise_ias + g.k_headwind * headwind / dens, g.v_max_ias)
        # never slower than a margin over the (estimated, iced) stall speed; more margin in turbulence
        v_cruise = np.maximum(v_cruise, (g.v_cruise_min_vs + g.k_turb_speed * turb) * vs1)
        # approach speed: slow down for tight turns, but not in strong wind (crab angle and ground
        # speed into wind would collapse)
        v_app = np.minimum(g.v_approach_ias + g.k_wind_approach * wind_spd / dens, v_cruise)
        v_app = np.maximum(v_app, np.minimum((g.v_approach_min_vs + g.k_turb_speed * turb) * vs1, v_cruise))
        v_tgt = np.where(near, v_app, v_cruise)
        # energy priority: give up climb when airspeed is short
        deficit = np.maximum(v_tgt - 1.0 - ias, 0.0)
        gamma_des = np.minimum(gamma_des, g.gamma_climb_max_rad - g.k_energy * deficit)
        # terrain floor: allowed descent shrinks to zero at the floor, climb below it
        floor = g.floor_agl_m + np.minimum(g.k_turb_floor * turb, 15.0)
        gamma_des = np.maximum(gamma_des, np.minimum(g.k_floor * (floor - alt), np.deg2rad(10.0)))
        gamma_m = obs["gamma"]
        n_cmd = (np.cos(gamma_m) + speed / G * g.k_gamma * (gamma_des - gamma_m)) / np.maximum(np.cos(bank_m), 0.5)
        n_cmd = np.clip(n_cmd, g.n_cmd_min, g.n_cmd_max)

        # ---------- 6. speed (throttle) ----------
        e_v = v_tgt - ias
        thr_raw = g.thr_trim + g.k_thr_p * e_v + self.thr_i + g.k_thr_climb * np.sin(gamma_des)
        sat = ((thr_raw >= 1.0) & (e_v > 0)) | ((thr_raw <= 0.0) & (e_v < 0))
        self.thr_i = np.where(sat, self.thr_i, np.clip(self.thr_i + g.k_thr_i * e_v * dt, -g.thr_i_lim, g.thr_i_lim))
        thr = np.clip(thr_raw, 0.0, 1.0)

        # ---------- 7. stall avoidance + protection ----------
        # load factor available with a CL margin at this IAS, minus any gust load the accelerometer sees
        # beyond what we commanded (an updraft raising the AoA): command less so the total stays below CLmax
        spd2 = (np.maximum(ias, 1.0) / vs1) ** 2
        gust_load = np.clip(self.nz_f - self.n_cmd_prev, 0.0, 1.0)
        n_avail = g.cl_margin * spd2
        n_cmd = np.minimum(n_cmd, np.maximum(n_avail - gust_load, 0.3))
        bank_lim = np.arccos(np.clip(1.0 / np.maximum(n_avail, 1.0), 0.0, 1.0))
        bank_lim = np.maximum(bank_lim, np.deg2rad(10.0))
        bank = np.clip(bank, -bank_lim, bank_lim)
        # protection: below 1.3 Vs (fully at 1.05 Vs) roll wings level, unload, full power
        s = np.clip((g.stall_margin * vs1 - ias) / (0.25 * vs1), 0.0, 1.0)
        # stall warning from sensors: the wing is not delivering the load factor we asked for, at low IAS
        # Upset: bank well beyond anything we command (a stall wing drop / spiral) -> same recovery, even if
        # the (synthetic or iced) airspeed reads high. (A lift deficit alone at high IAS is just a downdraft.)
        deficit = self.n_cmd_lag - self.nz_f
        upset = np.abs(bank_m) > g.bank_max_rad + np.deg2rad(12.0)
        warn = ((deficit > g.stall_warn_dn) & (ias < g.stall_warn_vs * vs1)) | upset
        s = np.where(warn, 1.0, s)
        bank = bank * (1.0 - s)
        n_cmd = (1.0 - s) * n_cmd + s * np.minimum(n_cmd, 0.6)
        thr = (1.0 - s) * thr + s * 1.0
        self.n_cmd_prev = n_cmd.copy()

        self.debug = dict(alt=alt, ias=ias, dz=dz, d_h=d_h, gamma_des=gamma_des, loiter=self.loiter.copy(),
                          extend=self.extend.copy(), fence=fence, stall_prot=s, wind=self.wind.copy(),
                          vs1_est=vs1, ice_est=self.ice_est.copy(), nz_f=self.nz_f.copy(), n_avail=n_avail,
                          turb=turb, stall_warn=warn)
        return np.stack([bank, n_cmd, thr], axis=1)
