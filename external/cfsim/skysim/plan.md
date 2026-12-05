# SkySim — fixed-wing UAV flight environment (first draft)

## Goal
A batched (vectorized NumPy) simulation of a small electric fixed-wing UAV flying to a marker in a
1 km arena, with realistic weather/atmosphere effects, simulated sensors, a classical autopilot that
flies to the marker using **sensor readings only**, and a browser UI to watch a flight under any
environment. Later (not in this draft): RL training, an interceptor aircraft, self-play.

Hackathon context: the env will later train RL policies with ~200+ parallel envs, so everything must
be batched over N environments (arrays with leading dim N). No per-env Python loops in the hot path.

## Tooling
- Python 3.12 venv at `.venv` (created). Deps: `numpy`, `pytest` only. Run with `.venv/bin/python`.
- Add new deps only if essential (stdlib preferred). UI uses Three.js from a CDN via importmap.
- Package: `skysim/`. Tests: `tests/`. UI: `server.py` + `web/`.

## Conventions (everyone must follow)
- Frame: ENU. x = east, y = north, z = up = height above ground (AGL), metres. Ground is flat at z=0.
- Arena: x, y in [-500, 500], z in [0, 400]. Field elevation above sea level is a condition
  (`field_elevation_m`), so altitude MSL = field_elevation_m + z.
- Angles in radians internally. Course/heading angle = atan2(vy, vx) (CCW from east).
- **Positive bank = right wing down = right turn = heading angle DECREASES.**
- SI units everywhere (m, s, kg, N, Pa, K). Temperatures in K internally; `_c` suffix for Celsius.
- Batched arrays: scalars per env are shape (N,), vectors (N, 3). Every function vectorized.
- RNG: `np.random.Generator` passed in explicitly. Deterministic given seed.
- No NaNs ever: guard divisions (airspeed floors, norm epsilons).

## Module plan & interfaces

### `skysim/config.py` — environment conditions (owner: impl-weather)
`Conditions` dataclass of (N,) float arrays + `sample_conditions(rng, n, overrides: dict|None) -> Conditions`
(overrides: field name -> scalar, applied to all envs) + `Conditions.subset/assign(mask, other)` helpers
for per-env resets + `Conditions.to_dict(i)` (plain floats for env i, for JSON/UI). Fields & random ranges:

| field | range | meaning |
|---|---|---|
| field_elevation_m | 0 – 2500 | ground elevation MSL |
| surface_temp_c | -20 – 42 | air temperature at ground |
| qnh_pa | 98500 – 104000 | sea-level-reduced pressure |
| lapse_rate_k_per_m | 0.0045 – 0.0098 | temperature drop with height (stable … dry-adiabatic) |
| surface_rh | 0.05 – 1.0 | relative humidity at ground |
| wind_speed_mps | 0 – 14 | mean wind at 10 m AGL |
| wind_from_deg | 0 – 360 | meteorological direction wind blows FROM, clockwise from north |
| shear_exponent | 0.10 – 0.30 | power-law (Hellmann) exponent, terrain roughness |
| veer_deg_per_100m | 0 – 10 | wind direction rotates clockwise with height |
| turbulence_scale | 0.3 – 2.5 | multiplier on Dryden intensities (mechanical + convective) |
| gust_rate_per_min | 0 – 4 | Poisson rate of discrete gusts |
| gust_max_mps | 0 – 8 | max discrete gust amplitude |
| thermal_strength_mps | 0 – 4 | peak thermal updraft (sun/insolation) |
| n_thermals | 0 – 6 (int) | number of thermals in arena |

Wind vector (blowing TOWARD) from `wind_from_deg` f: `v = -speed * [sin f, cos f, 0]`.

### `skysim/atmosphere.py` (owner: impl-weather)
`air_properties(z_agl, cond) -> dict` of (N,) arrays:
- Temperature: `T(z) = T_surface - lapse * z`.
- Surface pressure from QNH via ISA: `p_s = qnh * (1 - 0.0065*elev/288.15)^5.25588`; aloft hydrostatic with
  local lapse: `p = p_s * (T(z)/T_s)^(g/(R_d*lapse))`.
- Humidity: saturation vapour pressure (Buck/Tetens over water). Surface vapour pressure `e_s = RH*e_sat(T_s)`;
  **mixing ratio conserved with height** (`w = 0.622 e/(p-e)`), so RH rises with height; where it would exceed
  saturation, cap at e_sat and flag `in_cloud=True` (condensation / cloud). Report `rh`, `dewpoint_k`.
- Density of moist air: `rho = (p-e)/(R_d T) + e/(R_v T)` (humid air is LESS dense). R_d=287.058, R_v=461.495.
- Also: `density_altitude_m` (ISA altitude with the same density), `speed_of_sound`, `cloud_base_agl_m`
  (lifting condensation level, ≈125 m per °C of temperature–dewpoint spread at surface), `pressure_pa`, `temp_k`.
- `icing_rate(air) -> (N,)`: accretion rate (fraction/s) when in cloud with T in [-15, +1] °C (peak near -5 °C),
  0 otherwise. Typical: full icing (1.0) in ~60–120 s in moderate conditions.

### `skysim/weather.py` (owner: impl-weather)
Separable components so a second aircraft can be added later (shared fields, per-aircraft turbulence state):
- `mean_wind(pos, cond)`: power-law shear `U(z) = U10 * (max(z,1)/10)^alpha`, veer with height.
- `Thermals`: per env up to 6 thermals (centre x,y, radius 30–120 m, strength ~ thermal_strength*(0.5–1)),
  drifting with mean wind at 100 m. Profile `w(r) = w_peak*(1-(r/R)^2)*exp(-(r/R)^2)` (core lift, sink ring),
  grows from 0 at ground to full by ~60 m AGL. Small environmental sink between thermals (mass conservation).
  Must expose thermal list per env for the UI.
- `Gusts`: discrete "1-cosine" gusts (MIL-F-8785C shape), Poisson onset, random mostly-horizontal direction
  (some vertical), amplitude ≤ gust_max, duration 1–4 s.
- `Turbulence`: Dryden low-altitude model (MIL-F-8785C) intensities/length scales from wind at 20 ft and
  height (convert to feet internally; clamp h to [10, 1000] ft), × turbulence_scale, plus convective
  addition proportional to thermal_strength. Implemented as exact-discretized first-order (OU) filters per
  axis with time constant L/V_air (aircraft flies through a frozen field). u along mean wind, v lateral, w vertical.
- `Weather` facade: `reset(mask, cond, rng)`, `step(dt, pos, airspeed, t) -> wind (N,3)` = mean + thermals +
  gusts + turbulence at the aircraft; also `components(...)` dict for logging (mean, thermal, gust, turb).

### `skysim/aircraft.py` (owner: impl-aircraft)
Generic small electric fixed-wing UAV, 3-DOF point mass, coordinated flight, aero computed from
**air-relative velocity** `v_air = v_ground - wind`; integrated in inertial frame (so gusts/shear/thermals
act physically correctly).
- `AircraftParams` (batched, (N,)), with `sample_aircraft_params(rng, n, overrides)`; nominal:
  mass 3.0 kg (randomize payload 2.6–3.6), S=0.45 m², span 1.9 m, Oswald e=0.8, CD0=0.040 (×0.9–1.2),
  CLmax=1.3, CLmin=-0.6, n_max=+4.0 / n_min=-1.5 g, bank limit 60°, roll-rate limit 120°/s,
  electric prop thrust `T = T_static*(1 - V/V_pitch)*(rho/1.225)*throttle*battery_factor*cold_factor`,
  T_static=24 N (×0.85–1.1 battery/motor health), V_pitch=35 m/s, battery 50 Wh (start SoC 0.6–1.0),
  prop efficiency 0.6, avionics 5 W, `pitot_heater` bool (random 50%).
- State (batched): pos, vel (ground), bank, n_actual (load factor), throttle_actual, soc, ice (0–1),
  stalled flag, plus derived airspeed TAS/IAS, alpha-proxy CL.
- Controls `action (N,3)` = [bank_cmd rad, load_factor_cmd g, throttle_cmd 0–1] (clipped to limits).
- Actuator/response dynamics: bank first-order (tau 0.15 s) + roll-rate limit; load factor first-order
  (tau 0.2 s); motor spool first-order (tau 0.15 s).
- Forces: lift `L = clip(n*m*g, CLmin*q*S, CLmax_eff*q*S)` along lift direction
  `cos(bank)*up_perp + sin(bank)*right`, `up_perp` = world-up projected ⟂ to v_air, `right = x_w × up_perp`;
  drag `q*S*(CD0_eff + k_ge*K*CL^2)` opposite v_air, `K=1/(pi e AR)`; thrust along v_air; gravity.
  **Stall:** if demanded CL exceeds CLmax_eff → post-stall lift drop to ~0.8·CLmax and extra drag, `stalled=True`.
  **Ground effect:** induced drag factor `k_ge = (16h/b)^2/(1+(16h/b)^2)`.
  **Icing:** `ice` accumulates via atmosphere.icing_rate; CLmax_eff = CLmax*(1-0.35 ice), CD0_eff *= (1+1.0 ice),
  mass += 0.4 kg*ice. **Cold battery:** cold_factor = clip(1 - 0.012*(15 - T_c), 0.65, 1) below 15 °C.
  **Battery sag:** battery_factor = (0.85 + 0.15*soc) * health; SoC drains with T·V/eta + avionics power.
- Integrator: semi-implicit Euler at physics dt = 0.01 s (env runs 2 substeps per 50 Hz control step).
- IAS = TAS * sqrt(rho/1.225) (stall happens at a fixed IAS, not TAS — real effect).

### `skysim/sensors.py` (owner: impl-aircraft)
Realistic sensor suite returning a dict of (N,)/(N,3) arrays (the autopilot and later RL policy see ONLY this):
- GPS: position noise σ 1.5 m horiz / 3 m vert, velocity σ 0.2 m/s, 5 Hz update (sample-and-hold), 0.2 s latency.
- Barometric altimeter: altitude from measured static pressure using ISA + QNH setting (with a random QNH
  setting error ±100 Pa), noise 0.3 m → temperature-induced altitude error emerges naturally. Report AGL estimate.
- Pitot-static airspeed: IAS from dynamic pressure + noise 0.3 m/s; **pitot icing**: if ice > 0.4 and no heater,
  reading becomes blocked (frozen at last value then decays to ~0). OAT sensor (σ 0.5 K).
- Attitude/heading (IMU+mag): bank σ 1°, heading σ 2°, flight-path angle σ 0.5°.
- Marker position: known exactly (it's a waypoint).
- `SensorSuite` class with `reset(mask, rng)` and `read(truth, air, cond, t) -> obs dict`, plus
  `to_vector(obs, marker)` producing a flat relative observation vector for future RL.

### `skysim/autopilot.py` (owner: impl-aircraft)
Classical waypoint autopilot using only sensor obs. Batched.
- Lateral: desired **ground course** to marker from GPS (so crosswind crab is automatic);
  bank_cmd = -k * wrap(course_des - course_gps) (sign per convention), limit ±45°.
- Vertical: desired flight-path angle toward marker altitude (glide slope, clip ±12°), terrain floor
  (climb if baro AGL < 25 m); n_cmd = 1/cos(bank) + k_g*(gamma_des - gamma_meas) (+ altitude term), clip [0, 2.5].
- Speed (fly by IAS): throttle from IAS error around target 18 m/s + climb feed-forward.
  **Stall protection:** if IAS < 1.3·Vs_IAS → level wings partially, unload, full throttle.
  **Synthetic airspeed fallback:** if pitot looks blocked (IAS < 5 while GPS groundspeed > 8), use
  GPS groundspeed-based estimate (real autopilot feature).
- Exposes gains in a dataclass; tuned so calm success ≥ 95%.

### `skysim/env.py` + `skysim/scenarios.py` + `demo.py` (owner: impl-env, phase 2)
- `SkyEnv(n_envs, seed, scenario=None, overrides=None, max_time_s=90, control_hz=50, physics_hz=100, auto_reset=True)`
  - `reset() -> obs`, `step(action) -> obs, reward, terminated, truncated, info`; per-env auto-reset.
  - Start: random position in arena (≥ 400 m from marker where possible), altitude 60–150 m, random heading,
    airspeed 18 m/s along heading. Marker: random inside arena (margin 50 m), altitude 30–200 m.
  - Termination: `reached` (closest approach of the step segment within 10 m of marker), `crashed` (z ≤ 0),
    `out_of_bounds` (outside arena box), `timeout`. Info includes outcome codes, stall count, truth state,
    air properties, wind components, ice, soc, conditions.
  - Reward (placeholder for RL): progress toward marker + success bonus − crash/oob penalty.
  - `simulate_episode(scenario/overrides, seed, policy="autopilot") -> dict` matching the UI JSON schema below.
- `scenarios.py`: named presets (condition overrides + description): `calm_standard`, `hot_and_high`,
  `cold_dense`, `strong_crosswind`, `gusty_turbulent`, `thermals`, `icing_cloud` (low cloud base, near
  freezing, pitot heater off), `storm` (everything heavy), `random` (no overrides).
- `demo.py`: batch-evaluate autopilot per scenario (e.g. 256 envs each), print table: success %, crash %,
  out-of-bounds %, timeout %, % episodes with a stall, mean time-to-marker.

### UI: `server.py` + `web/` (owner: impl-ui)
- `server.py`: stdlib `http.server.ThreadingHTTPServer`, `--port` (default 8765). Serves `web/` and JSON API:
  - `GET /api/scenarios` → `[{name, description, overrides}]` plus `ranges` for every condition (min/max/default).
  - `POST /api/simulate` body `{scenario, overrides, seed}` → trajectory JSON (schema below).
  - `POST /api/batch` body `{scenario, overrides, n, seed}` → outcome stats for n flights.
  - Imports `skysim.env.simulate_episode` / batch eval; **if unavailable, falls back to a mock generator**
    producing schema-valid data so UI can be developed in parallel.
- Trajectory JSON schema:
```json
{
  "dt": 0.04,
  "arena": {"x": [-500, 500], "y": [-500, 500], "z": [0, 400]},
  "marker": [x, y, z], "marker_radius": 10,
  "conditions": {"field_elevation_m": ..., "...": ...},
  "derived": {"cloud_base_agl_m": ..., "surface_density": ..., "density_altitude_m": ..., "mean_wind_10m": [x,y,z]},
  "thermals": [{"x": .., "y": .., "radius": .., "strength": ..}],
  "outcome": "reached|crashed|out_of_bounds|timeout", "outcome_detail": "human-readable reason", "time_s": 42.1,
  "frames": {"t": [...], "pos": [[x,y,z],...], "vel": [[...]], "bank": [...], "tas": [...], "ias": [...],
             "ias_measured": [...], "wind": [[...]], "rho": [...], "density_altitude": [...], "in_cloud": [...],
             "ice": [...], "stalled": [...], "throttle": [...], "soc": [...], "load_factor": [...], "temp_c": [...]}
}
```
  Frames decimated to ~25 Hz.
- `web/index.html` + `web/app.js` + `web/style.css`: Three.js (pinned version via importmap from a CDN, with
  OrbitControls). Scene: 1 km ground grid, arena wireframe box, marker (glowing sphere + vertical pole),
  aircraft mesh built from primitives (fuselage, wings, tail) oriented by velocity + bank, fading trail,
  wind arrow at aircraft, thermals as translucent columns (opacity ∝ strength), cloud layer at cloud base
  (if inside arena), scene fog that thickens when aircraft is in cloud, sky colour tinted by temperature.
  Left panel: scenario dropdown, sliders for every condition (prefilled from scenario), pitot-heater toggle,
  payload/mass slider, seed + randomize button, **Fly** button. Playback: play/pause, speed 0.5×–8×,
  timeline scrubber, camera mode (orbit / chase). HUD: t, IAS/TAS, groundspeed, alt AGL, bank, density
  altitude, ρ, wind speed/dir at aircraft, ice %, battery %, status (STALL / IN CLOUD / PITOT BLOCKED).
  Small live charts (altitude, airspeed) under the HUD. Outcome banner at end. "Batch test" button showing
  success/failure breakdown for the current settings (from `/api/batch`).

## Tests (each owner writes tests for their modules)
- Atmosphere: ISA sea-level (15 °C, 101325 Pa, dry) ρ ≈ 1.225; ISA 1000 m ρ ≈ 1.112; humid < dry density;
  cloud base ≈ 125 m/°C spread; density altitude of ISA day ≈ geometric altitude; hot&high density altitude large.
- Weather: shear profile values; turbulence long-run std ≈ target σ; thermal peak/sink ring; gust 1-cos shape;
  determinism by seed.
- Aircraft: trimmed level flight holds altitude (±2 m / 20 s) in calm; steady banked turn radius ≈ V²/(g tan φ)
  (±5%); can't hold level flight below stall speed; dt convergence (dt vs dt/2 trajectories close);
  power-off glide loses total energy; uniform wind → ground track drifts at wind velocity; random actions
  never produce NaN; IAS < TAS at altitude.
- Autopilot/env: calm success ≥ 95% (N≥128); every scenario runs 90 s without NaN; outcomes classified.

## Steps
- [ ] Phase 1 (parallel): impl-weather (config, atmosphere, weather + tests) · impl-aircraft (aircraft,
      sensors, autopilot + tests, tuned with constant air/no wind harness) · impl-ui (server with mock + web UI)
- [ ] Phase 2: impl-env (env, scenarios, demo, wire server to real sim, tune autopilot across scenarios,
      `.claude/launch.json`)
- [ ] Phase 3: audit (independent physics review, run tests/demo, check UI loads, report issues)
- [ ] Fix iteration if needed

## Acceptance criteria
- `.venv/bin/python -m pytest -q` passes.
- `.venv/bin/python demo.py` prints per-scenario outcome table; calm success ≥ 95%; harsh scenarios show
  realistic, explainable failures (not NaNs/bugs).
- `.venv/bin/python server.py` → open http://localhost:8765, choose scenario/sliders, press Fly, watch the
  aircraft fly to the marker in 3D with HUD and outcome.

## Findings / notes (agents append here)

### impl-weather findings
Files: `skysim/__init__.py` (docstring only), `skysim/config.py`, `skysim/atmosphere.py`, `skysim/weather.py`,
`tests/test_atmosphere.py`, `tests/test_weather.py` (34 tests, green). Perf: `Weather.step` N=512 ≈ 0.16 ms,
N=2048 ≈ 0.43 ms; `air_properties`+`icing_rate` N=512 ≈ 0.06 ms.

Public API:
- config: `Conditions` (fields as table; `.n`, `.subset(mask)`, `.assign(mask, other)` — other has mask.sum() envs
  OR full N, `.copy()`, `.to_dict(i)`, `Conditions.field_names()`), `sample_conditions(rng, n, overrides=None)`
  (all fields drawn first, then overrides → overriding one field doesn't change the others for a seed; unknown key →
  KeyError), `default_conditions(n, overrides=None)` (deterministic UI defaults), `CONDITION_SPECS`,
  `CONDITION_RANGES` {name: {min,max,default,unit,description,integer}} for `/api/scenarios`, `MAX_THERMALS=6`.
  `n_thermals` is a float array of integers.
- atmosphere: `air_properties(z_agl, cond) -> dict` keys `temp_k, temp_c, pressure_pa, vapour_pressure_pa,
  mixing_ratio, rh, dewpoint_k, in_cloud, rho, speed_of_sound, density_altitude_m (MSL), pressure_altitude_m (MSL),
  cloud_base_agl_m, altitude_msl_m` (z clamped ≥ 0); `icing_rate(air, tas=None)` (1/60 s⁻¹ peak at −5 °C, triangular
  +1…−15 °C; optional TAS scaling ×clip(TAS/18, 0.3, 2)); helpers `saturation_vapour_pressure(T_k)`, `dewpoint_k(e)`,
  `cloud_base_agl(cond)`, `surface_pressure(cond)`, `isa_density_altitude(rho)`, `isa_pressure_altitude(p)`,
  constants `G0, R_D, R_V, ISA_RHO0, ...`.
- weather: `mean_wind(pos, cond)`, `mean_wind_speed(z, cond)`, `mean_wind_at_height(z, cond)`,
  `wind_direction_from_rad(z, cond)`, `dryden_low_altitude(h_m, w20)`, classes `Thermals`, `Gusts`, `Turbulence`,
  and `Weather(n, rng=None)` with `reset(mask, cond, rng=None, extra_turbulence=())` (mask: bool/idx/None=all;
  cond is the FULL-N Conditions, kept by reference), `step(dt, pos, airspeed, t=None) -> (N,3)`,
  `components() -> {mean, thermal, gust, turb, total, turb_sigma}`, `thermal_list(i)`, plus for a 2nd aircraft:
  `advance(dt)` (shared fields) + `sample(dt, pos, airspeed, turbulence=None) -> comps dict` + `new_turbulence()`.

Deviations / modelling choices:
- e_sat uses Magnus/Tetens (Alduchov–Eskridge 1996) instead of Buck — analytically invertible for dewpoint, <0.4 % error.
- Cloud: `cloud_base_agl_m` = LCL (125 m/K spread), and `in_cloud = z ≥ cloud_base` (air saturated, RH=1 above it)
  OR ambient supersaturation. This keeps the in-cloud flag consistent with the cloud layer drawn in the UI
  (pure conserved-mixing-ratio saturation would put the ambient cloud higher than the LCL for lapse < 9.8 K/km).
  RH = 1 at surface → fog from the ground up.
- Thermal profile (1−x²)e^(−x²) already has zero net flux; the extra environmental sink = total core flux / (1.2 km)²
  (≲0.3 m/s even for 6 strong thermals). Thermals live/wrap in a 1.2 km box; strength ramps (smoothstep) to full by 60 m.
- Dryden: all three axes first-order OU (u is exact Dryden; v/w are 2nd-order in the standard). Convective addition
  σ_uv = 0.35·ts, σ_w = 0.40·ts (quadrature with mechanical), all × turbulence_scale. Turbulence state starts in its
  stationary distribution at reset. Airspeed floored at 3 m/s; NaN/inf-safe.
- Gusts: one at a time per env, 1-cosine over the full duration D (peak at D/2), elevation ~N(0,15°) clipped ±45°,
  amplitude U(0.25,1)·gust_max; vertical part faded out below 50 m AGL. Gusts are time-only (shared across aircraft).

### impl-aircraft findings
Files: `skysim/aircraft.py`, `skysim/sensors.py`, `skysim/autopilot.py`, `tests/test_aircraft.py`,
`tests/test_autopilot.py`, `tests/_harness.py` (constant-air closed-loop harness; `python tests/_harness.py [N]`
prints a table). 25 tests green (~7 s). Perf N=512: `aircraft.step` ≈ 0.12 ms, `SensorSuite.read` ≈ 0.06 ms,
`Autopilot.act` ≈ 0.16 ms. Verified working with real `config.Conditions` + `atmosphere.air_properties` dicts.

Public API:
- aircraft: `AircraftParams` dataclass of (N,) arrays (fields: mass_kg, wing_area_m2, span_m, oswald_e, cd0, cl_max,
  cl_min, n_max, n_min, bank_max_rad, roll_rate_max_rad_s, thrust_static_n, health, v_pitch_mps, battery_wh,
  soc_start, prop_eff, avionics_w, pitot_heater(bool), tau_bank_s, tau_load_s, tau_throttle_s, cd_stall,
  poststall_cl_frac, ice_mass_kg, ice_clmax_loss, ice_cd0_gain; `.copy/.subset(mask)/.assign(mask, other)/.to_dict(i)`).
  `sample_aircraft_params(rng, n, overrides=None)`, `nominal_params(n, overrides=None)`.
  `AircraftState` (pos, vel, bank, load_cmd, throttle, soc, ice, stalled, air_heading + derived v_air, tas, ias, cl,
  load_factor, thrust, drag, power_w, stall_events; props groundspeed/course/gamma; `.copy()`, `.assign(mask, other)`).
  `init_state(params, pos, vel, wind=None, rho=None, throttle=0.4)` (vel = GROUND velocity; for "18 m/s airspeed
  along heading" pass `vel = 18*dir + wind`).
  `step(state, params, action(N,3), wind(N,3), rho(N,), temp_k(N,), icing_rate(N,)|float=0, dt=0.01) -> state`
  (mutates in place). `clip_action(action, params)`, `stall_speed_ias(params, ice=0, load_factor=1)`. `G`, `RHO_SL`.
- sensors: `SensorConfig` dataclass (all sigmas/rates), `SensorSuite(n, rng, config=None)` with `reset(mask=None, rng=None)`
  and `read(truth_state, air, cond, t, pitot_heater=None, marker=None) -> obs` — `air` needs `pressure_pa, temp_k, rho`
  (atmosphere.air_properties dict works), `cond` needs `qnh_pa, field_elevation_m` (Conditions works), t = (N,) or
  scalar time since reset. Obs keys: t, gps_pos(N,3), gps_vel(N,3), gps_age_s, baro_alt_agl, static_pressure_pa, ias,
  oat_k, bank, heading, gamma, marker(N,3 if given). `sens.pitot_blocked` (truth flag for UI "PITOT BLOCKED"; the
  obs `ias` is what `ias_measured` should show). `to_vector(obs, marker=None) -> (N,15) float32` (`OBS_VECTOR_FIELDS`),
  also `SensorSuite.to_vector`.
- autopilot: `AutopilotGains` dataclass, `Autopilot(n, gains=None)` with `reset(mask=None)` and
  `act(obs, dt_control, marker=None) -> action (N,3)`; `ap.debug` dict (alt, ias, dz, d_h, gamma_des, loiter, extend,
  fence, stall_prot, wind) handy for logging.

Tuned gains (defaults): cruise IAS 18 (+0.6×headwind, max 23), approach IAS 15 within 150 m, k_course 1.2 rad/rad,
bank ±45° (35° for turn-radius planning), γ +12°/−10°, k_gamma 1.5 /s, n_cmd ∈ [0, 2.5], floor 25 m AGL,
throttle trim 0.35 + P 0.08 + I 0.03 + 2.5·sin γ_des, stall protection below 1.3×9.1 m/s IAS, loiter radius
max(90, 2.2·R_turn), loiter enter/exit slopes 11°/6°, baro-bias fusion τ 5 s, wind estimator τ 8 s, geofence 60 m.

Harness (constant air, start ±400 m / 60–150 m AGL / random heading / 18 m/s; marker ±450 m / 30–200 m; 90 s;
success = closest approach ≤ 10 m; N=512): calm 100 %; 8 m/s crosswind 98.6 % (1 % timeout on long upwind legs,
0.4 % OOB); ρ=0.9 hot&high 100 %; random airframes 100 %; −15 °C 100 %. Extra: 12 m/s wind 90.6 % (timeouts);
pitot blocked at t=5 s (synthetic airspeed) 100 %; continuous icing 0.015/s w/ random airframes 94 % (stalls 8 %).

Design notes / deviations:
- Thrust health applied once: `T = T_static·health·(1−V/V_pitch)·(ρ/ρ0)·thr·(0.85+0.15·soc)·cold` (spec listed health
  twice). Thrust ≥ 0 (no windmill drag); 0 when soc = 0. Battery power uses max(V, 5 m/s) so static thrust costs energy.
- Stall has hysteresis: enter when CL demand > CLmax_eff (or < CLmin_eff), recover only when demand < 0.75·limit;
  stalled → CL capped at 0.8·CLmax_eff, +0.10 CD, roll-rate limit ×0.3. `stall_events` counts entries.
- Ice melts at 0.02/s when icing_rate = 0 and T > +1 °C. Battery temperature = OAT.
- Actuator lags use exact exponential discretisation; bank lag is additionally rate-limited.
- The aircraft does not stop at the ground: env must detect z ≤ 0 (crash). Ground-effect h clamped ≥ 0.
- GPS: latency = 0.2 s and 5 Hz implemented as capture→publish-after-latency with random clock phase; obs carries
  `gps_age_s` (receiver timestamp), autopilot extrapolates with it. White noise (no slow GPS bias).
- Autopilot altitude = baro corrected by a low-passed (baro − GPS) bias, so the QNH error / hot-day error is removed.
  Synthetic airspeed when pitot reads < 5 m/s with GPS speed > 8: |v_gps − wind_est| converted to IAS via ρ from
  static pressure + OAT. Anti-orbit: "extend" wings-level when the marker is inside the planned turn circle; loiter
  spiral around the marker when the height error is too steep for the remaining distance; geofence turns back
  60 m before the arena edge. Autopilot does NOT know about ice (stall IAS assumed clean) → iced aircraft can stall.

### impl-ui findings
Files: `server.py` (stdlib), `web/index.html`, `web/app.js`, `web/style.css` (Three.js 0.170.0 + OrbitControls via
jsdelivr importmap; no build step). Run: `.venv/bin/python server.py [--port 8765] [--host 127.0.0.1] [--mock]`
→ open http://localhost:8765. Keys: F fly, Space play/pause, C cycle camera, ←/→ seek 2 s, Esc close modal.

What server.py imports (lazily; it retries every 5 s until the import works, so no restart is needed once env.py lands;
`--mock` forces the mock):
- `skysim.env.simulate_episode(scenario=<str|None>, overrides=<dict|None>, seed=<int>) -> dict` — called with KEYWORD
  args; returns the plan trajectory schema. numpy arrays/scalars are fine (the server converts them, NaN/inf → null,
  floats rounded to 4 dp). Optional extras the UI uses: `aircraft{mass_kg, pitot_heater}`, `start[x,y,z]`,
  `thermals[i].drift[vx,vy]` (columns move with time), `frames.pitot_blocked` (used instead of the IAS heuristic),
  `compute_s` gets added by the server.
- `skysim.env.batch_evaluate(scenario=, overrides=, n=, seed=) -> {n, counts{reached,crashed,out_of_bounds,timeout},
  stall_pct, mean_time_to_marker_s, failure_reasons{reason: count}?, top_failure_reason?}`; other numeric keys are
  shown generically (the `*_pct` duplicates are hidden). Server clamps n to 1..4096.
- `skysim.scenarios.SCENARIOS` (dict name → {description, overrides}, or objects with those attributes, or a list
  with "name") and `CONDITION_RANGES` from `skysim.scenarios` (preferred) or `skysim.config`: field →
  {min, max, default, unit, description, integer}. Keys with `type: "bool"` and `pitot_heater` get no slider
  (pitot has a dedicated random/on/off select).
- `scenario=None` must be accepted (= no preset). The UI sends `None` when the user has set a field that the
  preset fixes back to RND, so the sliders stay authoritative.
- UI overrides: only the fields the user fixed (SET) are sent: Conditions field names + `mass_kg` (float) +
  `pitot_heater` (bool). Fields on RND are left to the sim to sample; after a flight the RND sliders move to the
  sampled values from `traj.conditions` / `traj.aircraft`.
- Errors raised by the real sim come back as HTTP 500 `{"error", "traceback"}` and show as a toast in the UI;
  bad requests get 400 `{"error"}`. The UI badge shows "SKYSIM PHYSICS" vs "MOCK DATA" from the `source` field.

### impl-env findings
Files: `skysim/env.py`, `skysim/scenarios.py`, `demo.py`, `tests/test_env.py` (21 tests), `.claude/launch.json`
("skysim-ui": `.venv/bin/python server.py --port 8765`). Full suite: 80 passed (~45 s). Edited `skysim/autopilot.py` (below).

API (`skysim.env`):
- `SkyEnv(n_envs, seed=0, scenario=None, overrides=None, max_time_s=90, control_hz=50, physics_hz=100, auto_reset=True)`;
  `reset(mask=None) -> obs` (sensor dict incl. `marker`), `step(action (N,3)) -> obs, reward, terminated, truncated, info`;
  `SkyEnv.obs_vector(obs) -> (N,15) float32` for RL. Independent RNG streams (env sampling / weather / sensors) from
  `SeedSequence(seed)`. Each substep: `air_properties` -> `Weather.step` -> `icing_rate(air, tas)` -> `aircraft.step`
  -> segment closest-approach + crash/oob checks; sensors read once per control step (after auto-reset, so the obs
  of a reset env is the first obs of its new episode). `info`: done, outcome (codes `RUNNING/REACHED/CRASHED/
  OUT_OF_BOUNDS/TIMEOUT`, names `OUTCOMES`), t, truth (copies, pre-reset), marker, wind components, air, conditions,
  `final` (per-episode stats incl. `reason` index into `REASONS`, valid where done). Callers with controller state must
  `ap.reset(info["done"])`. Reward placeholder: Δdistance/100 per step, +10 reached, −10 crash/oob.
- Start: x,y ∈ ±400 (first of 16 candidates ≥ 400 m from marker, else farthest), z 60–150, random heading, 18 m/s TAS
  + local mean wind. Marker: ±450, z 30–200. Reached = closest approach of each 10 ms segment ≤ 10 m.
- `split_overrides(scenario, overrides) -> (cond_ov, aircraft_ov)`: Conditions keys -> `sample_conditions`, any
  `AircraftParams` field (+ aliases mass, heater, soc, battery_soc, payload_mass_kg) -> `sample_aircraft_params`;
  unknown key / scenario -> ValueError listing valid keys. User overrides win over scenario presets.
- `simulate_episode(scenario=None, overrides=None, seed=0, policy="autopilot"|callable, max_time_s=90)` -> plan schema
  (25 Hz frames incl. `ias_measured`, `pitot_blocked`) + extras `start`, `aircraft` (all params), `thermals[i].drift`,
  `derived.freezing_level_agl_m`, `derived.stall_speed_ias_mps`, `outcome_reason`, `outcome_detail`, `min_dist_m`,
  `stall_count`, `max_ice`, `scenario`, `seed`; `conditions` also has mass_kg, pitot_heater, soc_start.
- `batch_evaluate(scenario=None, overrides=None, n=256, seed=0, max_time_s=90)` -> {n, counts{reached,crashed,
  out_of_bounds,timeout}, success/crashed/out_of_bounds/timeout_pct, stall_pct, pitot_blocked_pct,
  mean_time_to_marker_s, mean_max_ice_pct, failure_reasons{reason: count}, top_failure_reason}. Batch episode i is NOT
  the same flight as `simulate_episode(seed+i)` (one vectorised run, shared RNG).
- `scenarios.SCENARIOS` (9 presets, one-sentence descriptions) and `scenarios.CONDITION_RANGES` = config ranges +
  `mass_kg`, `pitot_heater` (type "bool"), `soc_start`.

Demo (`.venv/bin/python demo.py`, 256 flights each, seed 0, ~36 s total):
```
scenario           success  crashed out-bnds  timeout  stalled t_marker  top failure reason
calm_standard       100.0%     0.0%     0.0%     0.0%     0.0%   34.9 s  -
hot_and_high         97.3%     0.0%     0.4%     2.3%     0.0%   35.1 s  ran out of time before reaching marker (6)
cold_dense           99.6%     0.0%     0.4%     0.0%     0.0%   38.4 s  left arena boundary (1)
strong_crosswind     92.6%     0.0%     2.0%     5.5%     0.0%   44.3 s  wind too strong to make progress (13)
gusty_turbulent      89.5%     0.0%     1.2%     9.4%     0.8%   43.3 s  wind too strong to make progress (22)
thermals             99.2%     0.0%     0.4%     0.4%     0.4%   34.4 s  left arena boundary (1)
icing_cloud          78.5%     0.0%     1.2%    20.3%    23.0%   41.3 s  iced up, too slow to climb/reach marker (52)
storm                21.9%     0.0%    38.7%    39.5%    24.6%   30.9 s  wind too strong to make progress (101)
random               77.7%     0.0%     7.0%    15.2%     3.5%   41.4 s  wind too strong to make progress (37)
```
Failure explanations: storm/random/strong wind — mean wind at flight height (shear: 12 m/s at 10 m ≈ 20 m/s at 100 m)
≥ the aircraft's max level speed (~23–25 m/s IAS, less when thin/cold) -> blown out or no progress upwind. icing_cloud
(-4 °C, RH 96 % -> cloud base ≈ 70 m, rate ≈ 0.015/s): 74 % of flights get a blocked pitot (synthetic airspeed takes
over), ice -> 100 % doubles CD0, +0.4 kg, −35 % CLmax: full throttle can no longer climb to high markers (timeouts) and
23 % stall at least once (all recovered at altitude). hot_and_high (ρ≈0.85, DA ≈ 3.6 km): rare geometric misses of
markers near the arena edge at high ground speed (geofence + turn radius). No crashes occur in any preset: the
autopilot keeps a 25 m floor and markers are ≥ 30 m, stalls happen high enough to recover.

Perf (Apple Silicon, N=256, scenario random): 0.90 ms per control step (env incl. 2 substeps of atmosphere + weather
+ aircraft + checks, sensors: 0.74 ms; autopilot 0.15 ms) -> ~286k env-steps/s ≈ 5,700 simulated s per wall s.
N=1024: 1.8 ms (570k env-steps/s). N=1: 0.57 ms -> `simulate_episode` takes ~0.5–2.6 s.

Fixes to other modules: `autopilot.py` — (1) the "extend" (marker inside turning circle -> fly straight) test used
the worst-case (TAS+wind)² radius; in a strong crosswind markers 15 m off-track counted as "inside", the aircraft flew
wings-level past them and kept extending downwind for 30–40 s. Now r = max(TAS, GS)²/(g tan 35°) and never when the
course error < 12° (`extend_min_err_rad`). (2) Approach IAS = min(15 + 0.5·wind/dens, cruise) (`k_wind_approach`) so it
doesn't slow down (crab ~60°, groundspeed → 7 m/s) in strong wind. strong_crosswind 62→93 %, gusty 60→89 %,
random 60→78 %; harness crosswind 98.6→99.6 %; calm unchanged.

Server wiring: verified `server.py` loads the REAL sim ("source": "skysim"); /api/scenarios, /api/simulate (icing_cloud
+ mass override, 0.5 s), /api/batch (storm, n=128, 3.3 s) all valid. Unknown override -> HTTP 500 with a clear
ValueError message (server maps all sim exceptions to 500; a 400 would need a server.py change). Asked impl-ui to skip
the `pitot_heater` (type "bool") entry of `ranges` when building sliders, since the UI already has a pitot select.

### fix-stall findings (audit fixes: stall, gust AoA, adaptive stall protection, thermal sink, nits)
Files: `skysim/aircraft.py`, `skysim/sensors.py`, `skysim/autopilot.py`, `skysim/weather.py`, `skysim/env.py`,
`tests/test_aircraft.py`, `tests/test_autopilot.py`, `tests/test_env.py`, `tests/test_weather.py`. Suite: 100 passed (~55 s).
Perf N=256 random: 0.99 ms / control step (was 0.90), autopilot 0.19 ms.

**Stall is now costly (aircraft.py).** New `AircraftParams` fields (nominal): `poststall_cl_frac` 0.8→**0.55**,
`cd_stall` 0.10→**0.35**, `stall_recover_frac` **0.65**, `wing_drop_rate_rad_s` **60°/s**, `wing_drop_ice_gain` **2.0**,
`stall_roll_authority` **0.3**, `tau_pitch_s` **0.3**, `prop_diameter_m` **0.33**, `prop_eff` 0.6→**0.75** (now motor×prop-profile
efficiency on top of momentum-theory power). Model: stall when actual CL demand (command + gust) > CLmax_eff (or < CLmin_eff);
stall depth = excess CL / CLα (≤0.5 rad) → lift `(0.55 − 0.3·depth)·CLmax`, extra drag `0.35 + 1.2·depth`; wing drop =
uncommanded roll drawn at stall entry from the env's 4th RNG stream (`SeedSequence.spawn(4)`, first 3 streams unchanged):
side biased to the lower wing in a banked stall, rate `60°/s·U(0.3,1)·(1+2·ice)`, 35 % of it in a shallow stall → full in a
deep one; ailerons at 30 %; bank can exceed the commandable limit up to `BANK_UPSET_MAX` = 85°. Recovery needs CL < 0.65·CLmax
AND IAS ≥ 0.95·Vs1g. `step(..., rng=None)` (None → deterministic lower-wing drop at 65 %). New state: `dalpha, wind_prev,
wind_valid, wing_drop, cl_demand, stall_depth`. Results: full aft stick + full throttle, wings-level command: 98 % stalled,
**sinks ~6 m/s** (−180 m in 30 s; was +78 m); with a wing drop it spirals (−300 m); stalled 60° turn ≈ −215 m in 20 s (spiral; was +59 m);
a pull at 25 m AGL followed by a textbook recovery still hits the ground.

**Gust angle of attack (aircraft.py).** `d(dalpha)/dt = dot(d(wind)/dt, lift_dir)/TAS − dalpha/tau_pitch` (wind change seen at the
aircraft, incl. flying into a thermal edge; first step after init is ignored), `CL = CL_cmd + CLα·dalpha`, `CLα = 2πAR/(AR+2)`
(≈5.0/rad, property `params.cl_alpha`), clipped ±0.35 rad. Constant wind → dalpha ≡ 0, so trim/turn-radius/Galilean tests are
unchanged. +4 m/s updraft at 18 m/s → n ≈ 1.8 g, no stall; same gust at 10.5 m/s → stall; −4 m/s → n < 0.6. In `storm`
turbulence dalpha has mean 2°, p99 8.5° (σ_w ≈ 3 m/s with L_w = h near the ground — consistent with the Dryden model).

**Sensors.** New obs keys: `load_factor` (accelerometer, σ 0.05 g), `ice_detected` (0/1 vibrating-probe detector: trips only
while ice is accreting, 2 s latch, 5 % dropouts), `battery_soc` (σ 0.015, under-reads by 1e-4/W of load). `OBS_VECTOR_FIELDS`
15 → **19**: + `static_p/101325`, `battery_soc`, `load_factor/2`, `ice_detected` (OAT was already there).

**Autopilot (sensor obs only).** Stall speed estimated in flight: `Vs1 = sqrt(2 m g/(ρ0 S CLmax_eff))` from type data
(`mass_nominal_kg` 3.0, S, CLmax, ice mass/CLmax loss) + `ice_est` integrated from `ice_detected` (0.015/s while tripped,
−0.02/s when OAT > +1 °C). Margins: n_cmd ≤ 0.85·(IAS/Vs1)² minus measured gust load (accelerometer above command), bank so
1/cos fits that (≥10°), cruise ≥ (1.6 + 1.5·turb)·Vs1, approach ≥ (1.5 + 1.5·turb)·Vs1 where `turb` = accelerometer RMS about the
command (τ 3 s); terrain floor +20 m/g of turbulence (≤ +15 m). Protection below 1.3·Vs1 (full at 1.05): wings level, n ≤ 0.6,
full power; also triggered by a lift deficit (filtered command − accelerometer > 0.35 g below 1.5·Vs1) or a bank upset
(|bank| > 57°). Pitot health check: with icing detected, IAS ≥ 4 m/s below GPS-minus-wind for 0.5 s → synthetic airspeed (a
freezing tube is caught before its decaying reading triggers a fatal "unload" dive). Turn-rate prediction uses TAS. Removed
gain `vs_ias_nominal`. Tests: `Autopilot.act` with a hand-built obs dict records only sensor keys; identical readings with
different truth (mass, ice, stalled) → identical action.

**Weather.** Removed the double-counted uniform environmental sink (`env_sink` stays as an opt-in field, 0 by default;
`Thermals.core_flux()` helper). Test: 4-thermal field integrated over 1.4 km² has |net flux| < 1e-3 × core flux.

**Env.** Reward −`STALL_PENALTY` (0.01) per control step stalled. Max-ice/min-SoC stats only while live. Stall *sequences*
(re-stalls < 6 s apart fold into the first): records height, IAS, gust dalpha/ΔCL, load factor, negative-g flag, wing-drop
side/max bank, still-stalled-at-impact, last stall height/time. "Gust-induced" = |CLα·dalpha| > 0.08 at a stall entry. Crash
reason 5 now keyed on that; stall crashes count if stalled within 6 s of impact or still stalled. `outcome_detail` example:
"Stalled at 39 m AGL and 12.7 m/s IAS when an updraft/turbulence raised the angle of attack by ~4.4 deg (+0.39 CL on top of a
1.5 g manoeuvre), then stalled 1 more time trying to recover; the right wing dropped (bank reached 43 deg); it had unstalled but
was too low to pull out and hit the ground 5.8 s after the first stall (last stall at 29 m AGL, 3.9 s before impact)". Extras
(additive): frames `gust_aoa_deg`; episode `stall_time_s`, `gust_stall`; batch `gust_stall_pct`, `stall_crash_pct`.

**Power model.** `P = T (V + v_i)/η + P_avionics`, `v_i = −V/2 + sqrt(V²/4 + T/(2ρA))` (actuator disc, A from prop diameter):
static full power ≈ 340 W > full throttle at 18 m/s ≈ 330 W > cruise ≈ 110 W (old: static 200 W < full-throttle cruise 351 W).

Demo before → after (256 flights, seed 0):
```
scenario          success        crashed       out-bnds       timeout        stalled
calm_standard     100.0→100.0    0.0→0.0       0.0→0.0        0.0→0.0        0.0→0.0
hot_and_high       97.3→98.8     0.0→0.0       0.4→0.8        2.3→0.4        0.0→0.0
cold_dense         99.6→100.0    0.0→0.0       0.4→0.0        0.0→0.0        0.0→0.0
strong_crosswind   92.6→92.6     0.0→0.0       2.0→1.6        5.5→5.9        0.0→0.0
gusty_turbulent    89.5→88.7     0.0→0.0       1.2→1.6        9.4→9.8        0.8→3.9
thermals           99.2→99.2     0.0→0.0       0.4→0.4        0.4→0.4        0.4→0.0
icing_cloud        78.5→96.9     0.0→0.0       1.2→0.0       20.3→3.1       23.0→5.5
storm              21.9→18.8     0.0→5.9      38.7→25.8      39.5→49.6      24.6→57.0
random             77.7→77.7     0.0→0.8       7.0→5.5       15.2→16.0       3.5→6.6
```
Storm: 55 % of flights have a gust-induced stall, 5.5 % crash from stall in gust/turbulence (14 flights), the rest are wind
(blown out / no progress). Random: 2 stall crashes (pitot iced → stall with 93 % ice and an 84° wing drop; a downdraft
negative-g stall while diving). icing_cloud improved because the autopilot now infers ice (flies ≥1.6·Vs_iced) and catches the
pitot freeze early. Ablation (new physics, autopilot adaptation disabled: no ice estimate/pitot check/turbulence margins/
CL margin/stall warning): icing_cloud 69.5 % success / **17.2 % crash** (stall after pitot iced over), storm 12.9 % crash,
random 2.0 % crash — the physics is much harsher; the adaptive protection earns back most of it.

Not done: throttle-for-speed ice inference (the ice detector is enough and is what real aircraft use); in-flight mass
estimation (autopilot assumes nominal 3.0 kg; the 1.3·Vs margin covers the 3.6 kg payload); no change to the Dryden model
itself (near-ground L_w = h gives very sharp vertical turbulence — physically consistent, owned by weather).

### Findings — impl-bc (behaviour cloning of the autopilot)
Files: new `skysim/bc_data.py`, `skysim/bc_policy.py`, `collect.py`, `train_bc.py`, `eval_bc.py`, `tests/test_bc.py` (7 tests,
~1.5 s); edited `skysim/env.py` (`_make_policy` only: accepts `"bc"`, `"bc:<path>"` and any object with `act`/`reset`),
`demo.py` (`--policy {autopilot,bc,bc:PATH}`), `server.py` (optional `policy` field), `web/index.html` + `web/app.js`
("Pilot" dropdown). No physics / weather / sensor / autopilot change. Outputs: `data/bc_dataset.npz` (838 MB),
`models/bc_mlp.pt` (140 KB). Full suite: **107 passed** (~56 s).

Commands:
```
.venv/bin/python collect.py          # -> data/bc_dataset.npz   (~60 s)
.venv/bin/python train_bc.py         # -> models/bc_mlp.pt       (~25 s on MPS)
.venv/bin/python eval_bc.py          # AP vs BC side by side, 128 flights/scenario, seed 0 (~65 s)
.venv/bin/python demo.py --policy bc # demo table for the network
.venv/bin/python server.py           # UI: "Pilot" dropdown appears when models/bc_mlp.pt exists
```

**Dataset** (`bc_data.collect`): one auto-resetting `SkyEnv` per scenario, 96 envs for each of the 8 named scenarios +
384 envs for `random` (~33 % of the data), 7500 control steps (150 s) per env, autopilot + `ap.reset(info["done"])`.
Every 50 Hz step is a sample: `obs` = `to_vector(obs, marker)` (N,19) float32, `action` = autopilot command (N,3)
float32, plus `episode`, `scenario`, `t`; per flight `ep_outcome` (0 = still flying at the end of collection),
`ep_reason`, `ep_time_s`, `ep_len`, `ep_scenario`. **8,640,000 samples, 4,758 flights (3,606 finished: 3,159 reached,
19 crashed, 195 OOB, 233 timeout; 1,152 in progress), collected in 58 s** (149k samples/s). Samples from failed
flights are kept (the label is still the expert's command for that state, and the hard flights hold most of the
stall-protection / geofence / strong-wind behaviour); the outcome is stored so `train_bc.py --drop-failed` can
exclude them. Unfinished flights are kept too (dropping them would bias towards short flights). The env action has
exactly 3 columns (no pitot-heater control), so the recorded label is the complete env action.

**Model** (`bc_policy`): 19 → 128 → 128 → 3 MLP, tanh hidden, input normalisation (train-set mean/std as buffers in the
module), output `mid + half·1.05·tanh(z)` then clipped to the autopilot's command envelope read from `AutopilotGains`
(bank ±45°, load factor 0–2.5 g, throttle 0–1; the 5 % overshoot lets saturated commands — full throttle, bank limit,
which the autopilot uses a lot — be reached exactly). Loss: MSE with each action divided by its train-set std.
AdamW (lr 2e-3, weight decay 0.05, cosine → 5e-5), batch 2048, 10 epochs. Validation = 10 % of FLIGHTS (476 flights,
870k samples). Device: MPS (torch 2.15, Apple Silicon) — benchmarked 3.2 M samples/s vs CPU 1.7 M (batch 2048);
**training 22.8 s on MPS** (CPU measured 4 s/epoch ≈ 40 s). Checkpoint `models/bc_mlp.pt` = state_dict + obs mean/std + action
ranges + field names + metrics + dataset metadata (loads with `weights_only=True`). `BCPolicy` copies the weights into
NumPy: `act(obs, dt, marker)` / `reset(mask)` (no-op), 0.03 ms per call at N=1, 0.13 ms at N=256 (autopilot 0.11 / 0.17).

| action | std | train MSE | val MSE | train nMSE | val nMSE | train R² | **val R²** | val MAE |
|---|---|---|---|---|---|---|---|---|
| bank_cmd (rad) | 0.311 | 0.00766 | 0.00751 | 0.079 | 0.078 | 0.921 | **0.923** | 0.033 rad (1.9°) |
| load_factor_cmd (g) | 0.283 | 0.00602 | 0.00730 | 0.075 | 0.091 | 0.925 | **0.909** | 0.050 g |
| throttle | 0.306 | 0.01278 | 0.01854 | 0.136 | 0.198 | 0.864 | **0.812** | 0.086 |

Training notes: with the first 4.3 M-sample / 2.4 k-flight dataset the net overfit per FLIGHT (train nMSE 0.05 vs val
0.21 after 40 epochs; throttle val R² fell 0.76 → 0.63), and closed-loop success got worse with more epochs (calm 79 %
after 3 epochs vs 64 % after 40). Doubling the number of flights closed most of the gap (val ≈ train) and helped
closed-loop (calm 84 %); weight decay helped a little; input-noise augmentation (σ 0.1/0.3) and ReLU/SiLU hidden
layers were worse closed-loop (noise σ 0.3: calm 4 % — it blurs the fine terminal geometry), so tanh + wd was kept.

**Closed loop, 128 flights per scenario, seed 0, identical initial conditions/weather for both (`eval_bc.py`),
cells = autopilot / BC MLP in %:**
```
scenario            success        crashed       out-bnds       timeout        stalled       t_marker (s)
calm_standard     100.0 / 83.6    0.0 / 0.0     0.0 /  4.7     0.0 / 11.7     0.0 /  0.0    33.4 / 35.1
hot_and_high       98.4 / 53.1    0.0 / 0.0     0.0 / 21.1     1.6 / 25.8     0.8 /  0.0    35.4 / 35.1
cold_dense        100.0 / 64.8    0.0 / 0.0     0.0 / 13.3     0.0 / 21.9     0.0 /  0.0    37.1 / 42.5
strong_crosswind   96.9 / 35.2    0.0 / 0.0     0.8 / 32.0     2.3 / 32.8     0.0 /  0.0    45.3 / 43.9
gusty_turbulent    90.6 / 33.6    0.0 / 0.0     0.8 / 32.0     8.6 / 34.4     3.1 /  3.1    44.1 / 47.4
thermals          100.0 / 67.2    0.0 / 0.0     0.0 /  9.4     0.0 / 23.4     0.8 /  0.8    32.7 / 34.8
icing_cloud        96.1 / 31.2    0.0 / 4.7     0.0 / 30.5     3.9 / 33.6     3.1 /  7.8    38.7 / 40.2
storm              15.6 /  4.7    8.6 / 8.6    28.9 / 25.8    46.9 / 60.9    64.1 / 65.6    31.0 / 43.8
random             75.8 / 31.2    0.0 / 1.6     3.1 / 27.3    21.1 / 39.8     7.8 / 12.5    38.1 / 40.5
mean               85.9 / 45.0    1.0 / 1.6     3.7 / 21.8     9.4 / 31.6     8.9 / 10.0
```
(The autopilot column differs slightly from the 256-flight demo table above because n = 128.)

Why the clone fails (diagnosed with per-flight closest-approach geometry, 128 flights each):
1. **Near misses, then no recovery (dominant).** Almost every failed BC flight does get close: calm 21/21 failures
   pass within 50 m (19 within 20 m), cold_dense 45/45 (39 < 20 m), hot_and_high 56/60, strong_crosswind 66/83,
   icing 79/88. The marker is a 10 m sphere; after a near miss the aircraft is in states the expert almost never
   visited (marker behind, flying away), the errors compound and it times out circling or drifts out of the arena
   (OOB 5–32 % vs 0–3 %). Classic BC covariate shift — DAgger (not implemented, as instructed) or DART-style
   action-noise injection during collection would address exactly this.
2. **Vertical offset from the uncorrected baro bias.** At closest approach the BC flight is a median 3.6–6.3 m off the
   marker height vs 0.6–1.4 m for the autopilot. The autopilot removes the barometric bias (QNH-setting error,
   non-standard temperature) with a slow GPS complementary filter (internal state), but the 19-feature vector has
   no GPS altitude at all (`rel_up` and `baro_agl` are both baro), so the MLP cannot see the bias: in calm,
   corr(true dz at closest approach, baro error) = −0.64 for BC vs +0.09 for the autopilot. A few metres of height
   error eats most of the 10 m capture radius. Cheapest fix for any learned pilot: add a GPS-relative height
   feature (or the baro−GPS difference) to `to_vector`; not changed here because the 19-field layout is the RL contract.
3. **Missing autopilot internal state.** The MLP is a memoryless function of one observation; the autopilot carries the
   wind estimate (speed-to-fly +0.6×headwind, wind-dependent approach speed → BC's failures in wind are "wind too
   strong to make progress"), the loiter/extend modes with hysteresis and loiter direction (used in 10–28 % of AP
   flights per scenario), the throttle integrator (→ lowest R², 0.81), the ice estimate integrated from the ice
   detector (icing_cloud: 31 % vs 96 %, 4.7 % crashes) and the turbulence / filtered-accelerometer stall margins.
   These are only partly recoverable from the instantaneous features.
4. Geofence turn-backs (6–28 AP flights per 128) are rare and tied to a 3 s look-ahead; the clone often turns late,
   which shows up as OOB in hot_and_high / thermals (fast ground speed / thermals drift).
Storm is hard for both (wind ≥ aircraft speed); BC loses most of the remaining successes there.

### Findings — impl-dagger (GPS height input + DAgger)
Files: new `skysim/bc_eval.py` (closed-loop eval with closest-approach geometry, process-pool `compare`),
`skysim/dagger.py` (shadow-labelled rollouts, aggregation, retraining, loop), `dagger.py` (CLI), `tests/test_dagger.py`
(6 tests, ~2.5 s); edited `skysim/sensors.py` (20th feature, `N_OBS_VECTOR_V1`), `skysim/bc_policy.py` (input width from
the checkpoint, field-subset loading, named models `MODELS` / `resolve_model` / `best_model_name`, `train(n_inputs=,
init_model=)`), `skysim/env.py` (`_make_policy` accepts `bc_v1|bc_gps|bc_dagger`, docstring), `skysim/bc_data.py`
(docstring), `train_bc.py` (`--n-inputs`, default out `models/bc_gps.pt`), `eval_bc.py` (rewritten: any set of pilots,
several seeds, `--json`), `demo.py` (named pilots), `server.py` + `web/index.html` (one Pilot option per model),
`tests/test_bc.py` / `tests/test_autopilot.py` (19 -> 20 features). No physics / weather / sensor-measurement /
autopilot change. Full suite: **113 passed** (~63 s).

Models: `models/bc_mlp.pt` (original v1, 19 inputs, unchanged), `models/bc_gps.pt` (BC+GPS), `models/dagger/round{1..5}.pt`,
`models/bc_dagger.pt` (= round 5, the final DAgger network), `models/dagger/log.json` (per-round log).
`"bc"` (demo `--policy bc`, API `policy: "bc"`) = best existing model in the order bc_dagger > bc_gps > bc_v1.
The UI Pilot dropdown offers "Autopilot", "Network (BC)", "Network (BC+GPS)", "Network (DAgger)" (only those whose file
exists; `/api/scenarios` → `policies`); the server still accepts only names (whitelist `autopilot, bc, bc_v1, bc_gps,
bc_dagger`), never paths; mock mode lists only `autopilot` and ignores the policy.

Commands:
```
.venv/bin/python collect.py          # -> data/bc_dataset.npz, now 20 features (~60 s, 873 MB; same flights as before)
.venv/bin/python train_bc.py         # -> models/bc_gps.pt (~23 s MPS); --n-inputs 19 reproduces bc_mlp.pt bit-exactly
.venv/bin/python dagger.py           # 5 rounds -> models/dagger/round{1..5}.pt + models/bc_dagger.pt (~7 min)
.venv/bin/python eval_bc.py          # autopilot + every trained model, 128 flights/scenario, seed 0 (~15 s, 16 procs)
.venv/bin/python eval_bc.py -p autopilot -p bc_v1 -p bc_gps -p models/dagger/round1.pt ... -p bc_dagger --seed 0 --seed 2026
.venv/bin/python demo.py --policy bc # = DAgger network
```

**1. GPS height feature.** Appended `baro_minus_gps/10` = (baro altitude − GPS altitude extrapolated over the fix age
with the GPS vertical velocity) / 10 m — exactly the per-step baro-bias measurement the autopilot's complementary filter
averages (QNH error + non-standard temperature; std ≈ 10 m in the data, GPS vertical noise ≈ 3 m per fix). Chosen over
"marker height relative to GPS altitude" because that would be ~collinear with `rel_up` (same tens of metres, differing by
a few), forcing the net to learn a small difference of two large normalised inputs; as a separate offset the smooth baro
`rel_up` keeps the geometry and the new input carries only the bias. Stateless (to_vector stays a pure function); the
net can weight but not filter the GPS noise. `BCPolicy` reads `obs_fields` from the checkpoint and selects those columns
from the current vector, so the 19-input v1 model loads and flies unchanged (reproduces its old results exactly); a
checkpoint asking for a field `to_vector` no longer produces raises a ValueError naming the field.
Training-seed check (same data, 10 epochs): v1 layout 45.0 / 39.0 % (seeds 0 / 1), BC+GPS 56.0 / 51.1 % → the feature is
worth ≈ +11 points; median height miss at closest approach 5.3 → 2.6 m for both seeds.

**2. DAgger.** Per round: the current net flies the BC collection mix (96 envs × 8 named scenarios + 384 random,
7500 steps, auto-reset, seeds disjoint from collection/eval), an `Autopilot` is stepped in shadow mode on the same obs
stream every step and reset with the env's done mask; its command is the label, the net's is executed (β = 0). After each
step the shadow autopilot's `n_cmd_prev` is set to the load factor actually executed (`sync_cmd`): in normal use they are
identical; without it the autopilot would read (its own unexecuted g command − measured g) as turbulence / gust load /
stall warning. Aggregate = base 8.64 M + 4.32 M new samples per round (every 2nd control step kept), retrain from
scratch with the train_bc recipe (10 epochs; 33 → 80 s as the aggregate grows), evaluate.
Memory: float32 throughout, peak ≈ 3 GB RAM at round 5 (30.2 M × 20 features + device copy); rollouts run in a 12-process
pool (~11 s/round). Disk: the 5-round aggregate would be ≈ 3.1 GB, so it is NOT kept — only `data/bc_dataset.npz`;
`dagger.py` regenerates everything deterministically (verified: a 3-round and a 5-round run gave bit-identical rounds 1–3).
`--save-rounds-data PATH` stores the DAgger samples (aggregate = base + that file; 1.3 GB for 3 rounds) if wanted.
Design tests, round 1 (seed-0 eval, mean success; ±~5 points noise): β = 0 **70.6 %** vs per-step β = 0.5 **59.3 %**
(mixed rollouts stay near the expert's distribution: 88 % on-policy success, few recovery states); warm start
(4 epochs, lr 1e-3) 71.3 / 76.6 / 77.3 % (rounds 1–3) vs from scratch 70.6 / 74.7 / 77.7 % → no difference, kept scratch;
`sync_cmd` off 71.4 % vs on 70.6 % → no measurable effect at round 1 (kept on as the semantically correct choice).
Rounds 4–5 were run because round 3 still gained 3 points; they plateau (77.4, 78.0).

**Final comparison** (`eval_bc.py`, 128 flights/scenario; success %, seed 0 | seed 2026 pooled mean in the last rows):
```
scenario           autopilot   BC (v1)    BC+GPS    round1    round2    round3    round4    DAgger(r5)
calm_standard          100.0      83.6      93.8      88.3      96.1      93.8      98.4      97.7
hot_and_high            98.4      53.1      70.3      85.2      88.3      89.8      89.1      87.5
cold_dense             100.0      64.8      81.2      91.4      98.4     100.0      99.2      99.2
strong_crosswind        96.9      35.2      44.5      71.9      71.9      80.5      78.1      82.0
gusty_turbulent         90.6      33.6      38.3      59.4      64.1      72.7      71.1      72.7
thermals               100.0      67.2      71.9      92.2      98.4      94.5      95.3      96.9
icing_cloud             96.1      31.2      59.4      82.8      86.7      93.8      89.1      90.6
storm                   15.6       4.7       1.6       7.8       7.0       8.6      12.5       7.8
random                  75.8      31.2      43.0      56.2      61.7      65.6      64.1      67.2
mean success % (s0)     85.9      45.0      56.0      70.6      74.7      77.7      77.4      78.0
mean success % (s2026)  84.8      44.1      53.1      69.7      74.3      77.7      76.9      78.0
mean out-bnds % (s0)     3.7      21.8      19.6      11.6      11.7       9.9      10.2      10.1
mean timeout % (s0)      9.4      31.6      22.7      17.3      13.0      12.0      11.8      11.5
med |dz| m, both seeds  1.07      5.18      2.60      1.87      1.92      1.80      1.78      1.72
near-miss fails %, both 24.0      74.6      66.5      56.2      49.9      45.5      44.3      41.5
```
(med |dz| = median |true height − marker height| at the closest 3-D approach, all flights; near-miss fails = share of
FAILED flights whose closest approach was < 50 m.) Rounds 3–5 are indistinguishable within noise (77.2–78.0 pooled).

Contribution: GPS input +10 points (45 → 55 pooled) and halves the height miss; DAgger another +23 points (55 → 78),
mostly by removing near-miss-then-lost flights (failures 1047 → 508 over 2304 flights, near-miss share 67 → 42 %) and
out-of-bounds drift (21 → 11 %); the remaining gap to the autopilot is 7.4 points.

Remaining failure modes (DAgger vs autopilot, seed 0): (1) out-of-bounds 10 % vs 4 % — late geofence turn-backs in wind
(strong_crosswind 8.6 vs 0.8 %, gusty 12.5 vs 0.8 %, hot_and_high 6.2 vs 0 %); (2) gusty_turbulent 73 vs 91 % and
random 67 vs 76 %: timeouts in strong wind, where the autopilot's speed-to-fly uses its filtered wind estimate;
(3) storm 8 vs 16 % (both poor). Root cause is unchanged from impl-bc finding 3: the label depends on autopilot state the
memoryless MLP cannot see (wind estimate, loiter/extend modes with hysteresis, throttle integrator, ice estimate). DAgger
makes it worse to imitate offline — val R² for bank drops 0.92 → 0.64 on the aggregated on-policy data, because in
off-nominal states the expert's mode choice is the hidden part — while still helping closed-loop a lot. Next steps: give
the net memory (frame stack of a few seconds or a GRU) or expose filtered estimates (wind, baro bias) as features.

### Findings — impl-memory (memory for the cloned pilot: frame stack vs GRU)
Files: new `skysim/bc_memory.py` (sequence bookkeeping, stacked-frame + GRU models, truncated-BPTT trainer, checkpoints,
stateful NumPy wrappers `StackPolicy` / `GRUPolicy`, `load_policy` dispatcher, `model_cost`), `tests/test_bc_memory.py`
(6 tests, ~3 s); edited `skysim/dagger.py` (stateful rollouts, sequence storage, `SequenceAggregate`, `arch=`, `resume`),
`dagger.py` (`--arch {mlp,stack,gru}`, `--resume`, memory-model options), `skysim/bc_eval.py` (`paired_diff`,
`offline_r2`, `policy_cost`), `eval_bc.py` (`--ref` significance markers, per-seed means, `--cost`, `--offline`),
`skysim/bc_policy.py` (`MODELS` + `bc_stack`/`bc_gru`, labels, `BEST_ORDER`), `skysim/env.py` (`BC_NAMES`, `_make_policy` loads
any checkpoint format), `server.py` + `web/index.html` (whitelist + Pilot options), `demo.py` (names). No physics / weather /
sensor / feature-vector / autopilot change; `bc_mlp.pt`, `bc_gps.pt`, `bc_dagger.pt`, `models/dagger/*` untouched and the MLP
DAgger path is unchanged (same jobs, same data). Full suite **119 passed** (~55 s).

**Autopilot state inventory** (what one observation does not show, and how long it remembers):
| state | update | time scale | drives |
|---|---|---|---|
| `nz_f`, `n_cmd_lag` | EMA | 0.3 s | gust load, stall warning |
| `n_cmd_prev` | previous g command | 1 step | gust load, stall warning (= previous action) |
| `pitot_sus_t`, `pitot_bad` | timer + hysteresis | 0.5 s / event | synthetic airspeed |
| `turb_var` | EMA of (nz − n_cmd_lag)² | 3 s | stall margins, target speed, terrain floor |
| `baro_bias` | EMA vs GPS (5 Hz) | 5 s | height error dz (glide slope, loiter) |
| `wind` | EMA of GPS − air velocity | 8 s | speed-to-fly, approach speed, turn radii → extend/loiter/fence geometry |
| `extend` | hysteresis (1.05 R on, 1.35 R off) | a few s | wings level |
| `loiter`, `loiter_dir` | hysteresis (slope 11° on, 6° off), direction latched at entry | 10–60 s | spiral bank, climb law |
| `thr_i` | integrator 0.03/(m/s·s), ±0.6 | tens of s | throttle (≈ previous throttle − P − feed-forward) |
| `ice_est` | integrator +0.015/s while detector trips, −0.02/s if OAT > 1 °C | whole flight | stall-speed estimate |
So: 0.3 s – 8 s for the filters (a few seconds of history recovers them), the whole flight for the ice estimate and loiter latch
(no short window can), and the previous action gives `n_cmd_prev` exactly and the throttle integrator nearly.

**Designs.** Both take the 20 features + the previously EXECUTED command (neutral 0 rad / 1 g / 0.35 at a flight start).
* A — stack (`bc_stack`): MLP 163 → 128 → 128 → 3 on [x_t, a_{t−1}, x_t − x_{t−l}] with l = 0.1, 0.2, 0.5, 1, 2, 4, 8 s
  (log-spaced over the 0.3–8 s filter constants; differences normalised separately so rates are easy to read; history
  padded with the flight's first frame). Ring buffer of 401 frames per env.
* B — GRU (`bc_gru`): e = tanh(W[x_t, a_{t−1}]) (128) at 50 Hz → GRU (128) updated every 5th step (10 Hz) → head on [e, h]
  (128 → 3) at 50 Hz. 10 Hz recurrence makes 10 s = 100 BPTT steps (and costs 5× less on board); the head still acts every
  50 Hz step on the current observation. Truncated BPTT on random windows of the flight-contiguous stream: 10 s burn-in
  (no grad, no loss) + 5 s loss, hidden state reset at flight starts exactly like `reset(mask)`, 64 windows/batch, 10 epochs,
  AdamW 3e-3 (wd 0.01), clip 1. Tried: 256 windows/batch (too few steps: base-data val R² bank/n/thr 0.913/0.904/0.890),
  64 windows H=64 (0.942/0.936/0.907), **64 windows H=128 (0.947/0.942/0.926, kept)**, 50 Hz GRU with 4 s + 2 s windows
  (0.954/0.941/0.868, 2.4× slower — no gain). Stack on the same data (no prev. action): 0.957/0.950/0.901; MLP 0.923/0.909/0.812.
* DAgger (generalised `skysim/dagger.py`): the network's history / hidden state is carried across steps and reset with the
  env's done mask; rollouts keep full-rate 50 Hz sequences of every 2nd env (= the MLP's 4.32 M rows/round) plus the executed
  previous action; base data gets a_{t−1} = the autopilot's previous label. Round 0 = BC on the base data, trained by `run`.
* Previous-action input: BC alone collapses with it (copycat: base-data val R² 0.98/0.98/0.99 but closed-loop 14 % stack,
  3–19 % GRU; without it 37–43 % stack) because a_{t−1} ≈ a_t at 50 Hz in expert data. DAgger repairs that (on-policy rows
  have the network's own a_{t−1}). 3-round exploratory runs, seed 0: stack with a_{t−1} 69.3 → 74.2 → **79.2**, without
  75.9 → 77.3 → 77.6; GRU with 60.8 → 67.0 → 70.3, without 63.4 → 63.5 → 71.5 (H=64). Kept a_{t−1} for both (it is literally
  autopilot state and the stack run was still rising). Lag sets were not swept further (time); the no-history ablation
  is the BC-only result above.
* Final runs: `dagger.py --arch stack --rounds 5` and `dagger.py --arch gru` + `--rounds 5 --resume` (5 rounds each since
  both were still clearly improving at round 3). Seed-0 eval per round: stack 14.1 / 71.1 / 75.6 / 77.3 / 78.0 / **78.5**;
  GRU 18.5 / 62.5 / 64.8 / 74.3 / 73.0 / **73.1** (MLP DAgger: 56.0 / 70.6 / 74.7 / 77.7 / 77.4 / 78.0). Wall-clock: stack
  1182 s, GRU 945 + 899 s; training dominates (stack 80 → 281 s/round, GRU 128 → 444 s/round, vs MLP 33 → 80 s) because the
  data stays in host memory and is gathered per batch (see memory). Rollouts ~11 s/round, eval ~18 s.
* Memory: per-sample arrays at 5 rounds = 30.2 M rows × (20 + 3 + 3) float32 + bookkeeping ≈ 3.4 GB (3 rounds: 2.4 GB).
  `SequenceAggregate` fills one preallocated buffer (no concat copies) and training gathers batches from host memory
  (zero-copy torch views → device per batch) instead of copying the dataset to MPS. Measured peak (`/usr/bin/time -l`):
  RSS 7.7 GB / footprint 8.6 GB (stack, 5 rounds), RSS 7.9 GB / footprint 11.1 GB (GRU, 5 rounds) — down from 12–18 GB
  footprint of the first device-resident 3-round runs, but above the MLP DAgger's ~3 GB. float16 storage was not used
  (it quantises the short-lag differences, e.g. 0.1 s altitude change, below their signal). Disk: +5 MB of checkpoints,
  no new data files (`--save-rounds-data` still optional); everything regenerates from data/bc_dataset.npz via the CLI.

**Final comparison** (`eval_bc.py -p autopilot -p bc_dagger -p bc_stack -p bc_gru --seed 0 --seed 2026 --ref bc_dagger`;
128 flights/scenario/seed, identical flights for every pilot; success %, both seeds pooled; * / ** = paired difference vs
the DAgger MLP > 2 / > 3 SE over the same flights):
```
scenario              autopilot   DAgger MLP   stack+DAgger   GRU+DAgger
calm_standard            100.0*        98.0          99.2          98.0
hot_and_high              99.2**       89.5          91.0          87.1
cold_dense               100.0         99.6          98.4          96.1*
strong_crosswind          95.3**       83.2          82.0          67.2**
gusty_turbulent           87.9**       72.3          73.4          58.6**
thermals                  99.6**       96.1          94.9          93.8
icing_cloud               95.7**       89.8          87.1          84.4*
storm                     15.2**        7.4          10.5           9.4
random                    75.4**       65.6          65.6          61.3
mean success %            85.4**       78.0          78.0          72.9**    (seed 0 / 2026: 85.9/84.8, 78.0/78.0, 78.5/77.6, 73.1/72.7)
paired diff vs MLP           -            -       +0.1 ± 0.6    −5.1 ± 0.7
mean out-of-bounds %       4.1         11.1          10.7          13.5
mean timeout %             9.6         10.4          10.7          12.8
median |dz| m (all)       1.07         1.72          1.22          1.46
near-miss share of fails  24.0         41.5          38.9          51.8
failed flights (of 2304)   337          508           506           625
```
Per-scenario stack − MLP (pp, ±SE): calm +1.2±0.9, hot +1.6±1.7, cold −1.2±0.9, crosswind −1.2±2.6, gusty +1.2±2.8, thermals
−1.2±1.0, icing −2.7±2.2, storm +3.1±1.7, random 0.0±2.0 — **none significant**. Height miss: stack beats the MLP on 62 % of
flights, median paired |dz| −0.30 m (real: 2304 paired flights). GRU − MLP: crosswind −16.0±2.9, gusty −13.7±3.1 (real),
the rest within noise or slightly negative. `"bc"` now resolves to `bc_stack` (78.04 vs 77.95 % pooled — the literal
"best mean" rule; it is a tie, so bc_dagger is equally good and 2× cheaper).

**Held-out imitation R² (bank / load factor / throttle)** (`eval_bc.py --offline`; fresh flights, 32 envs × 60 s per scenario):
| | expert states (a_{t−1} teacher-forced) | the network's own states (shadow autopilot labels) |
|---|---|---|
| DAgger MLP | 0.889 / 0.930 / 0.822 | **0.654** / 0.902 / 0.747 |
| stack+DAgger | 0.851 / 0.968 / 0.940 | **0.596** / 0.921 / 0.867 |
| GRU+DAgger | 0.912 / 0.957 / 0.944 | **0.598** / 0.875 / 0.863 |
(own aggregate val R² at the last round: stack 0.647/0.931/0.858, GRU 0.679/0.921/0.891, MLP 0.639/0.909/0.728.)
Memory fixes throttle (+0.12 on both state sets: the integrator) and helps the load factor, but NOT bank.

**Why bank does not improve** (on-policy bank error split by the shadow autopilot's mode, 864 k steps each):
| mode (share of steps) | MLP: share of bank SSE / RMSE | stack | GRU |
|---|---|---|---|
| loiter (~5 %) | 64 % / 40° | 70 % / 44° | 61 % / 41° |
| geofence turn-back (2 %) | 18 % / 32° | 13 % / 31° | 15 % / 32° |
| extend (3–4 %) | 9 % / 19° | 8 % / 20° | 9 % / 17° |
| stall protection (<1 %) | 3 % | 2 % | 2 % |
| normal (~89 %) | 14 % / 4.2° | 14 % / 4.6° | 20 % / 5.6° |
Two-thirds of the bank error is the loiter spiral: a hysteretic mode (enter at an 11° slope, leave at 6°) with an orbit
direction latched at entry and a vector field around a clipped centre, lasting 10–60 s. In DAgger rollouts the network is
usually NOT spiralling when the shadow autopilot is, so the label is the autopilot's "join my circle" command while the
trajectory says nothing about when (or with which direction) the mode was entered — the relevant event lies beyond any 8 s
window, and the GRU would have to learn a 10–60 s latch from ~5 % of the data with 5 s of BPTT. Geofence/extend are
look-ahead geometry rules (3 s prediction, turn-radius tests) that are already instantaneous; memory adds nothing there.
Because 89 % of the time the clone is as good as before and the mode errors dominate the failures (late geofence turns,
spiral-vs-direct disagreements near the marker), better throttle and height estimates do not move closed-loop success.

**Latency / size** (`eval_bc.py --cost`; one batched `act()` incl. `to_vector`, NumPy, this Mac's CPU):
| pilot | params | FLOPs / 50 Hz step | state (floats/env) | ms/call N=1 | ms/call N=256 |
|---|---|---|---|---|---|
| autopilot | – | – | – | 0.106 | 0.161 |
| DAgger MLP | 19,587 | 38,656 | 0 | 0.026 | 0.134 |
| stack | 37,891 | 75,264 | 8,023 (401-frame ring) | 0.032 | 0.161 |
| GRU | 135,427 | 111,513 avg (268 k on update steps, 72 k otherwise) | 131 | 0.030 | 0.193 |
All are trivial for a small drone: ≤ 0.27 MFLOP per step = ≤ 14 MFLOP/s at 50 Hz (a Cortex-M7 does ~100+ MFLOP/s);
weights 76 KB (MLP) / 152 KB (stack) / 540 KB (GRU) in float32; the stack's 32 KB ring buffer is its main RAM cost
(could be cut to the 7 lag taps by storing every 5th frame and interpolating, not done).

**Verdict.** Neither memory model beats the DAgger MLP meaningfully. The frame stack ties it (78.0 vs 78.0 %, paired
+0.1 ± 0.6) while cutting the median height miss by ~30 % (1.72 → 1.22 m) and lifting throttle R² 0.75 → 0.87; the GRU is significantly
worse (−5.1 ± 0.7, mainly −14…−16 points in crosswind/gusts), probably under-trained relative to the stack (its training
is step-limited: base-data R² still rising at 10 epochs, and a 10 Hz recurrence + 5 s BPTT is not enough to learn the slow
wind/loiter state the strong-wind scenarios need) — I did not find a GRU setting that fixed it within the budget. The
remaining gap to the autopilot (7.4 points) sits in discrete, hysteretic mode logic (loiter, geofence, extend) rather
than in the continuous filters memory recovers. Remaining failure modes (stack): out-of-bounds 10.7 % vs 4.1 % (late
turn-backs in wind: crosswind/gusty/hot), timeouts in gusty_turbulent / random (73 / 66 vs 88 / 75 %), storm (both poor).
Next steps that target this: expose the mode-relevant estimates (wind, loiter/fence flags) as features or targets
(auxiliary losses predicting the autopilot's `debug` state from history), or weight the rare mode states in training.
