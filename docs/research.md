# cfsim research: Crazyflie 2.1+ physics, firmware stabiliser, Flow deck, radio, battery

Author: research-params agent. Date: 2026-12-03. Everything here is meant to be ported directly by `impl-sim`.
Each number has a source tag `[Sx]` (see §0) plus file/line or section. Numbers marked **ASSUMPTION** have no
primary source and must be treated as tunable / randomised.

---------------------------------------------------------------------------------------------------------------------

## 0. Sources and versions (pinned)

| tag | source | version / commit |
|---|---|---|
| [FW] | bitcraze/crazyflie-firmware, `master` | commit `2231bbfe9eef830363c722694538a16a661a276a` (2026-12-02). URLs below are `https://github.com/bitcraze/crazyflie-firmware/blob/2231bbf/<path>#L<n>` |
| [FW-PR1465] | crazyflie-firmware PR #1465 "New method for battery compensation" (merged 2025-06-24) — introduced the per-propeller V_motor→thrust cubics and the 29 g mass discussion | https://github.com/bitcraze/crazyflie-firmware/pull/1465 |
| [FW-PR1526] | PR #1526 "Add battery compensation and thrust curves for brushless" (merged 2025-10-31) — THRUST_MAX rationale | https://github.com/bitcraze/crazyflie-firmware/pull/1526 |
| [FW-PR1559] | PR #1559 "Update sysid values" (merged 2025-12-18) — current 2.1+ THRUST_MIN/MAX and THRUST2TORQUE | https://github.com/bitcraze/crazyflie-firmware/pull/1559 |
| [FW-SYSID] | `tools/system_id/README.md`, `tools/system_id/system_id.py` in [FW] | same commit |
| [CFLIB] | bitcraze/crazyflie-lib-python `master` | commit `80842af` (2026-11-23) |
| [CFW] | utiasDSL/crazyflow `main` (identified models now live in `crazyflow/dynamics/*`) | commit `f33bdea27fd1a85d60d01e4e3db27e1381c78630` (2026-11-30); PyPI `crazyflow` 0.4.0 (Python ≥3.11, JAX, MuJoCo) |
| [GPD] | utiasDSL/gym-pybullet-drones `main` | commit `781e434` (2026-11-21). The pycffirmware integration (`envs/CFAviary.py`, `examples/cf.py`) was **removed** in `d01d268` (2026-08-16, PR #316); last version is at `fb26cc60db558ff806566409b9a84e1e2eeef9af` |
| [PYCFF] | utiasDSL/pycffirmware `main` (SWIG wrapper of a 2022 fork of the firmware) | last commit `d8fe657` (2022-09-13) |
| [RLT] | rl-tools/rl-tools (L2F simulator) | commit `b32d998` (2026-03-23), `include/rl_tools/rl/environments/l2f/parameters/dynamics/crazyflie.h`; PyPI `l2f` 2.0.18 |
| [BZ-21P] | Bitcraze Crazyflie 2.1+ product page | https://www.bitcraze.io/products/crazyflie-2-1-plus/ (fetched 2026-12-03) |
| [BZ-PROP] | Bitcraze 47-17 propeller page | https://www.bitcraze.io/products/propellers-47-17/ |
| [BZ-BAT] | Bitcraze 250 mAh battery datasheet | https://www.bitcraze.io/documentation/hardware/250mah_battery/250mah_battery-datasheet.pdf |
| [BZ-BATTEST] | Bitcraze blog "Experimental battery testing feature" (2021-02) | https://www.bitcraze.io/2021/02/experimental-battery-testing-feature/ |
| [BZ-PWM] | firmware doc `docs/functional-areas/pwm-to-thrust.md` (2015 + 2021 thrust-stand data) | [FW] |
| [BZ-FLOW] | Flow deck v2 product page; "Getting started with the Flow deck"; blog "Go with the Flow" (2023-11-27) | https://www.bitcraze.io/products/flow-deck-v2/ ; https://www.bitcraze.io/documentation/tutorials/getting-started-with-flow-deck/ ; https://www.bitcraze.io/2023/11/go-with-the-flow-relative-positioning-with-the-flow-deck/ |
| [LUIS16] | C. Luis, J. Le Ny, "Design of a Trajectory Tracking Controller for a Nanoquadcopter", arXiv:1608.05786 (2016), Table 2.3.1, Eq. 2.6.1 (quotes Förster 2015 ETH BSc thesis system-ID values) | https://arxiv.org/html/1608.05786v1 |
| [ESCH24] | J. Eschmann et al., "Data-Driven System Identification of Quadrotors Subject to Motor Delays", arXiv:2404.07837, §IV-A (Crazyflie 2.1) | https://arxiv.org/html/2404.07837v2 |
| [NS2] | G. Shi, W. Hönig et al., "Neural-Swarm2", IEEE T-RO 2021 (Crazyflie downwash) | https://whoenig.github.io/publications/2021_T-RO_Shi.pdf |
| [KAN19] | X. Kan et al., "Analysis of Ground Effect for Small-scale UAVs in Forward Flight", IEEE RA-L 2019 (Crazyflie 2.0 validation) | https://par.nsf.gov/servlets/purl/10181219 |
| [GH2118] | bitcraze discussion #2118 (Dec 2025), Flow deck vs mocap hover | https://github.com/orgs/bitcraze/discussions/2118 |
| [FORUM-LAT] | Bitcraze forum, latency thread (W. Hönig: "roundtrip latency is around 4 ms") | https://forum.bitcraze.io/viewtopic.php?p=22179 |
| [BZ-LINK] | Bitcraze blog "Link performance metrics" (2024-10-28) | https://www.bitcraze.io/?p=13467 |
| [PMW] | PixArt PMW3901MB datasheet (via search summaries: 80 mm–∞ range, 42° FoV, 7.4 rad/s max) | e.g. https://docs.px4.io/v1.17/en/sensor/pmw3901.html |
| [ISO7730] | Draught model background (ISO 7730 valid for v < 0.5 m/s, Tu 10–60 %); Lestinen et al. 2018 (occupied-zone mean speeds 0.1–0.5 m/s, usually < 0.35 m/s, Tu 20–80 %) | https://www.aivc.org/sites/default/files/106_1.pdf ; https://acris.aalto.fi/ws/portalfiles/portal/41562284/ |

---------------------------------------------------------------------------------------------------------------------

## 1. Physical parameters

### 1.1 Mass

| quantity | value | source |
|---|---|---|
| Crazyflie 2.1+ takeoff weight (stock, with 250 mAh battery) | **29 g** | [BZ-21P]; firmware `CF_MASS 0.029f` — [FW] `src/platform/interface/platform_defaults_cf2.h#L54` |
| Measured spread of stock CF 2.x | 28.1–29.9 g (Bitcraze), 28.3 g (independent precise scale) | [FW-PR1465] comments by ArisMorgens / jglane |
| Flow deck v2 | **1.6 g** | [BZ-FLOW] product page; also [RLT] crazyflie.h mass comment |
| 250 mAh battery alone | 7.1 g | [BZ-BAT] |
| Crazyflow `cf2x_P250` model mass | 31.8 g (stock + marker deck; see PR1465 discussion of "34.54 g with marker deck") | [CFW] `crazyflow/dynamics/first_principles/params.toml` `[cf2x_P250]` |
| gym-pybullet-drones cf2x | 27 g | [GPD] `assets/cf2x.urdf` |
| L2F crazyflie | 30.6 g (= 27 + 1.7 SD deck + 0.3 SD card + 1.6 flow deck) | [RLT] crazyflie.h |

**Recommendation:** our drone = stock 2.1+ + Flow deck v2 → **m = 0.0306 kg**, randomise U[0.0295, 0.0320] kg.

### 1.2 Geometry, motor numbering, spin directions

Firmware numbering (all sources agree): **M1 front-right, M2 back-right, M3 back-left, M4 front-left** (X configuration,
body x forward / y left / z up).

Derivation (consistent across 4 independent places):
- Force/torque mixer [FW] `src/modules/src/power_distribution_quadrotor.c#L98-L107`:
  `m1 = T/4 - τx/(4a) - τy/(4a) - τz/(4k)`, `m2 = … - τx + τy + τz`, `m3 = … + τx + τy - τz`, `m4 = … + τx - τy + τz`
  with `a = 0.7071·ARM_LENGTH`. Since τx = Σ yᵢfᵢ and τy = −Σ xᵢfᵢ: M1 (y<0, x>0) = front-right, M2 back-right,
  M3 back-left, M4 front-left.
- Crazyflow MJCF rotor sites: motor0 (+0.0325, −0.0325), motor1 (−,−), motor2 (−,+), motor3 (+,+) — [CFW] `crazyflow/drones/cf2x_P250.xml#L72-L75`.
- gym-pybullet-drones cf2x.urdf prop0 at (0.028, −0.028), prop1 (−0.028, −0.028) … — [GPD] `assets/cf2x.urdf`.
- L2F rotor positions identical ordering — [RLT] crazyflie.h.

Spin directions (viewed from above): **M1 and M3 spin CCW; M2 and M4 spin CW.**
- Bitcraze: "The propeller 47-17 should rotate CCW (mount on M1 and M3)"; 47-17R CW on M2/M4 — [BZ-PROP].
- Consistent with firmware yaw sign: a CCW rotor produces a reaction torque −z on the body, so raising M1/M3 thrust
  gives negative yaw torque: force/torque mixer has `−yawPart` on M1/M3 ([FW] `power_distribution_quadrotor.c#L104-L107`),
  L2F torque directions `{-1,+1,-1,+1}` ([RLT]), GPD `z_torque = -t0 + t1 - t2 + t3` ([GPD] `BaseAviary.py` `_physics`),
  Crazyflow `mixing_matrix[2] = [-1, 1, -1, 1]`.
- Body yaw torque: **τz = κ·(−f1 + f2 − f3 + f4)** with κ = THRUST2TORQUE (§1.4).

Arm length:
| source | centre→rotor (m) | rotor offset along body x/y (m) |
|---|---|---|
| firmware `ARM_LENGTH 0.046` [FW] `platform_defaults_cf2.h#L47` (used by force-torque mixer as 0.7071·0.046) | 0.046 | 0.0325 |
| Crazyflow `L = 0.03253` "distance of the motors to the body axes" + MJCF sites ±0.0325 [CFW] | 0.046 | 0.0325 |
| Neural-Swarm2 "9 cm rotor-to-rotor" [NS2] §VI | ≈0.045 | ≈0.032 |
| Förster 2015 via [LUIS16] Table 2.3.1 `d = 39.73 mm`; GPD `arm=0.0397`, sites 0.028; L2F 0.028 | 0.0397 | 0.028 |

**Recommendation:** rotor positions (±0.0325, ±0.0325, 0) m (firmware + Crazyflow CAD), randomise offset ±8 %
(covers the Förster value 0.028 at the low end only partially — note in uncertainties). Rotor plane is ~12 mm above
the CoM ([CFW] `cf2x_P250.xml#L76` prop bodies at z = 0.012).

Propeller radius: 23.1 mm for the legacy 45 mm props ([LUIS16] Table 2.3.1 `r = 23.1348e-3`; GPD `prop_radius`).
2.1+ ships the 47-17 props ([BZ-21P] lists "Propellers 47-17") → r ≈ 23.5 mm. Use **R = 0.0235 m**.

### 1.3 Inertia

| source | Ixx | Iyy | Izz (kg·m²) | mass basis |
|---|---|---|---|---|
| Förster 2015 via [LUIS16] Table 2.3.1; GPD cf2x.urdf uses 1.4e-5/1.4e-5/2.17e-5 | 1.395e-5 | 1.436e-5 | 2.173e-5 | 27 g CF2.0 |
| Crazyflow `cf2x_P250`/`L250` params.toml ("TODO from L250") | 16.8e-6 | 16.8e-6 | 29.8e-6 | 31.8–32.8 g incl. marker deck |
| Crazyflow MJCF (visual/contact only, not used by dynamics) | 2.3951e-5 | 2.3951e-5 | 3.2347e-5 | — |
| L2F [RLT] | 9.417e-6 | 9.644e-6 | 1.746e-5 | 30.6 g |
| [ESCH24] identified Izz; literature median row | — | — | 1.955e-5 (ident.), median Ixx 1.400e-5 | CF 2.1 27 g |

No 2.1+-specific identification exists (Crazyflow marks theirs TODO). Flow deck (1.6 g, ~1 cm below CoM) adds only
~2e-7 kg·m² to Ixx/Iyy. **Recommendation:** nominal **J = diag(1.45e-5, 1.45e-5, 2.25e-5)** (Förster + small deck
contribution, symmetric x/y), randomise each ±20 % (covers L2F low and Crazyflow high values). Products of inertia: 0.

### 1.4 Thrust map: PWM → motor voltage → thrust, and yaw torque

**Current firmware model (Bitcraze thrust stand, 2.1+ propellers, default build)** — [FW]
`platform_defaults_cf2.h#L57-L75` (enabled by Kconfig `ENABLE_THRUST_BAT_COMPENSATED` default **y** and
`CRAZYFLIE_21_PLUS` default — [FW] `Kconfig#L86-L113`):

```
V_motor = V_bat · PWM / 65535                     # PWM = 16-bit motor ratio, V_bat = battery terminal voltage
f(V_motor) [N, per motor] = c0 + c1·V + c2·V² + c3·V³
  c0 = -0.02476537915958403
  c1 =  0.06523793527519485
  c2 = -0.026792504967750107
  c3 =  0.006776789303971145
THRUST_MIN = 0.012817578393224994 N   (per motor; inversion valid above this; V ≈ 0.774 V)
THRUST_MAX = 0.12 N                   (per motor; full-scale of the 16-bit thrust command)
THRUST2TORQUE κ = 0.0069928948992470565 m   (yaw reaction torque = κ · f per motor)
```
Evaluated: f(1.0 V)=20.5 mN, f(2.0)=52.8, f(2.5)=76.8, f(3.0)=112.8, f(3.08)=120 (=THRUST_MAX), f(3.3)=142.3 mN.
The fit data were taken over the range where the motors can actually be driven; extrapolation above ≈3.2 V motor
voltage is unvalidated (the fit increases monotonically; clamp V_motor ≤ V_bat anyway).
Legacy-propeller cubic (for reference / randomisation): c = (−0.014830744918356092, 0.04724465241828281,
−0.01847364358025878, 0.005960923942142), κ = 0.007350862856566459 ([FW] `#L84-L91`).

Cross-checks:
- Crazyflow `cf2x_P250` rotor curves (Bitcraze/TUM thrust stand): `f = −3.620e-7·rpm + 1.6061e-10·rpm²` N,
  `τ = −2.2665e-9·rpm + 1.11495e-12·rpm²` N·m — ratio τ/f = 0.0070 m across 13–28 krpm (matches κ). Hover
  (71 mN) ≈ 22,200 rpm. [CFW] `crazyflow/dynamics/first_principles/params.toml` `[cf2x_P250]`.
- 2015 Bitcraze measurement (old CF2.0 motors/props, PSU, "scale + bottle" fixture): total thrust 28.6 g at 56.25 %
  PWM / 3.67 V; 57.9 g at 93.75 % / 3.30 V; table in [BZ-PWM]. This is 20–30 % higher than the 2025 curves at the
  same motor voltage — older hardware + a fixture prone to ground effect; **do not use** for 2.1+.
- Förster 2015 (CF2.0): `RPM = 0.2685·PWM + 4070.3`, `f = 3.1582e-10·RPM²` N, `τ = 7.9379e-12·RPM²` N·m
  ([LUIS16] Eq. 2.3.4, 2.3.7, 2.6.1). Used by GPD (`kf=3.16e-10`, `km=7.94e-12`, per RPM²) and by CFAviary's
  PWM→RPM conversion. Ignores battery voltage.
- L2F: per-motor `f = 0.00352526 + 0.01437313·u + 0.09223048·u²` with u ∈ [0,1] the normalised motor command
  (max 0.110 N/motor), κ = 4.665e-3 m, hover u = 0.726 ([RLT] crazyflie.h).
- [ESCH24] (CF 2.1, data-driven): `f = 0.0213 − 0.0112·u + 0.1201·u²`, κ = 4.548e-3 (literature 3.7e-3 … 6.25e-3).

**What the drone needs at hover (2.1+ cubic):**

| mass | per-motor f | V_motor | firmware thrust cmd (force units, §2.6) | PWM at V_bat = 4.0 / 3.8 / 3.6 / 3.4 / 3.2 V |
|---|---|---|---|---|
| 29.0 g | 71.1 mN | 2.399 V | 38,842 | 39,308 / 41,377 / 43,676 / 46,245 / 49,135 |
| **30.6 g (with Flow deck)** | **75.0 mN** | **2.470 V** | **40,985** | **40,471 / 42,601 / 44,968 / 47,613 / 50,589** |
| 31.8 g | 78.0 mN | 2.521 V | 42,592 | 41,300 / 43,474 / 45,889 / 48,589 / 51,625 |

(V_bat here = loaded terminal voltage. Computed from the cubic; script in §12.)
So with battery compensation the **thrust command at hover is ≈ 41,000 and roughly constant over the flight**, while the
logged `motor.m1..m4` PWM rises from ~40 k to ~50 k as the battery drains. The legacy pre-2025 firmware (no
compensation) had hover thrust ≈ 36,000–44,000 (`PID_VEL_THRUST_BASE 36000` [FW] `platform_defaults_cf2.h#L154`).

**Thrust-to-weight:** collective commandable thrust via the 16-bit thrust setpoint = 4·0.12 = 0.48 N → T/W = 1.60 at
30.6 g (this cap is the design choice of [FW-PR1526]/[FW-SYSID] `system_id.py#L30-L44`: `THRUST_MAX = 0.48/4` for P250,
chosen so it is reachable at all states of charge). Physical max at PWM = 65535 depends on the loaded V_bat:
4·f(V_bat) = 0.96 N at 4.0 V, 0.72 N at 3.6 V, 0.53 N at 3.2 V — but the battery sags ~1 V at full throttle (§6), so the
real sustained max is ≈ 0.45–0.6 N (T/W ≈ 1.5–2). Neural-Swarm2 reports max thrust 65 g for a 34 g CF 2.x
(T/W 1.9) ([NS2] Table I). Attitude terms can push individual motors above 0.12 N (cmd > 65535 before capping,
§2.7).

### 1.5 Motor (rotor) dynamics

| source | model | time constant(s) |
|---|---|---|
| [ESCH24] §IV-A, CF 2.1, data-driven from flight | 1st order on thrust/rpm | **Tm = 0.072 s**; "manufacturer step response ≈ 0.073 s"; their ref [2] 0.065 s |
| [CFW] `cf2x_P250` `rotor_dyn_coef = [5.1726, 8.1477e-5, 0.0, 2.0953e-4]` (Bitcraze thrust-stand dynamic test, PR1559 era) | `ω̇ = a(ωc−ω)+b(ωc²−ω²)` if ωc>ω else `c(ωc−ω)+d(ωc²−ω²)`, ω in RPM | linearised: τ_up = 1/(a+2bω) = 0.114 s, τ_down = 1/(2dω) = 0.108 s at hover (22.2 krpm); τ_up 0.147 s / τ_down 0.236 s at 10 krpm; 0.102/0.084 s at 28.5 krpm |
| [CFW] `cf2x_L250` (legacy props) | same form, `[7.3556, 0, 0, 2.4444e-4]` | τ_up 0.136 s, τ_down ≈ 0.14 s |
| [CFW] `so_rpy_rotor` / `so_rpy_rotor_drag` P250 (closed-loop flight fit, thrust state) | `ḟ = k(f_cmd − f)` | 1/17.27 = 0.058 s / 1/8.655 = 0.116 s |
| [RLT] L2F | 1st order on normalised rpm, asymmetric | rising **0.0555 s**, falling **0.2494 s** ("from manufacturer plot") |
| [GPD] | none (instant RPM) | 0 |

Note: Bitcraze's thrust-stand dynamic data were taken *with battery compensation enabled*
([FW-SYSID] README "Dynamic parameters"), whose 0.1 s battery-voltage LPF (§2.7) adds apparent lag on steps (the PR1465
author notes the filter "probably slows down the motor speed convergence a bit"). If our sim models the compensation
filter and battery sag explicitly (it should), the pure motor time constant is closer to the ~0.07 s of [ESCH24].

**Recommendation:** first-order lag on a "thrust-equivalent rotor speed" w (f = k_w·w², so the lag acts on speed, not
force), asymmetric: **τ_up = 0.07 s** (randomise U[0.045, 0.12]), **τ_down = 0.09 s** (U[0.06, 0.25]).
For the Crazyflow comparison use Crazyflow's own rotor model and parameters (the `motor` channel then is RPM).

### 1.6 Aerodynamic drag

| source | model | coefficients |
|---|---|---|
| [CFW] `cf2x_P250` `drag_matrix` (identified in `so_rpy_rotor_drag`, reused in first_principles) | `F_body = D · v_body`, D diagonal | **D = diag(−0.01351483, −0.01351483, −0.01677452) N/(m/s)** |
| [CFW] `cf2x_L250` | same | diag(−0.01495, −0.01495, −0.01390) |
| Förster 2015 via GPD `_drag` | `F = −K·(Σωᵢ[rad/s])·v`, K = (9.1785e-7, 9.1785e-7, 10.311e-7) kg/rad | at 2.1+ hover Σω ≈ 4·2325 rad/s → (8.5e-3, 8.5e-3, 9.6e-3) N/(m/s) |
| [FW] Kalman drag model | `DRAG_B_X/Y/Z = 0` (disabled) | `platform_defaults.h#L249-L258` |

**Recommendation:** linear body-frame drag on air-relative velocity, `F_b = D·R^T(v − v_air)`, D = Crazyflow P250,
randomise ×U[0.6, 1.4]. (Quadratic drag negligible below ~3 m/s for a 30 g quad.) Optional rotor-drag scaling with
Σω (Förster form) is not needed indoors.

### 1.7 Gyroscopic / rotor-inertia effects

Crazyflow P250 `prop_inertia = 26.97e-9 kg·m²` (motor+prop) [CFW]. At hover ω ≈ 2325 rad/s each rotor carries
h ≈ 6.3e-5 N·m·s; net is zero in hover (2 CW + 2 CCW). Reaction torque on yaw during a motor speed change
`τz,react = −Σ sᵢ·J_r·ω̇ᵢ` (sᵢ = +1 for CCW rotors M1/M3, −1 for CW) is of the same order as the drag-torque change
during fast yaw transients (≈5e-5 vs 9e-5 N·m for a 2000-rpm step in 0.1 s). Gyroscopic coupling `−ω_body × h_rotors`
is small. **Recommendation:** include as an option (default ON, cheap), J_r = 2.7e-8 kg·m².
Sign check of Crazyflow's implementation: its `rotor_momentum` = Σ mix_z·J_r·ω equals −(true h_z) for M1/M3 CCW, and
the torque terms `(ω_y·rm, −ω_x·rm, +ṙm)` are consistent with that ([CFW] `first_principles/dynamics.py` lines
~150-165 of the file).

### 1.8 Ground effect

Models found:
- Cheeseman–Bennett (hover): `T_IGE/T_OGE = 1 / (1 − (R/4z)²)`.
- Li et al. correction: `T_in/T_out = 1 − ρ (R/4z)²`; Li identified ρ = 8.6; Kan et al. fit ρ* = 3.4 on Hummingbird
  hover data, validated their models on a Crazyflie 2.0 (R = 0.023 m), and found ground influence up to z ≈ 5R
  ([KAN19] §IV-A, Eq. 6).
- gym-pybullet-drones `PYB_GND`: per-propeller additive force `kf·ω²·11.36859·(R/(4·z_prop))²`, z clipped below at
  `GND_EFF_H_CLIP = 0.25·R·sqrt(15·ω_max²·kf·11.37/T_max)`; ignored if |roll| or |pitch| ≥ 90° ([GPD]
  `BaseAviary.py` `_groundEffect`, cf2x.urdf `gnd_eff_coeff="11.36859" prop_radius="2.31348e-2"`). Equivalent to
  ρ ≈ 11.4 in the small-correction limit.
- Crazyflow example plugin (for the brushless cf21B): `gain = 1/(1 − μ·(D/(8z))²)`, μ = 2, z_min = 0.02 m, gain ≤ 2
  ([CFW] `examples/plugins/ground_effect.py`).

Magnitudes at rotor height z (R = 0.0235): z = 3 cm → (R/4z)² = 0.0383; z = 5 cm → 0.0138; z = 10 cm → 0.00345.
ρ = 4 gives +18 %, +5.8 %, +1.4 %; ρ = 11.4 gives +77 % (needs clip), +18.7 %, +4.1 %.

**Recommendation:** per-rotor `f_i ← f_i / (1 − ρ·(R/(4·z_i))²)` with z_i = height of rotor i above the floor
(CoM height + rotor offset rotated into the world; rotor plane ≈ +12 mm above CoM), **ρ = 4** (randomise U[2, 9]),
z_i clipped at ≥ 0.02 m and gain clipped at ≤ 1.4, applied only when the body z axis points up (cos tilt > 0.5).
Ceiling effect: ignore (stretch). Crazyflie sits ~3–4 cm rotor height when landed → takeoff starts in ground effect.

### 1.9 Downwash between drones (stretch goal)

Data point: two small Crazyflies (34 g) hovering 30 cm on top of each other: downwash on the lower one is **9 g
(≈0.09 N)**; interactions with neighbours can exceed 10 g; Bitcraze-era practice used ≥ 60 cm vertical safety distance
([NS2] §I and §VII). GPD's `PYB_DW` model: `F_z = −α·exp(−½(Δxy/β)²)`, `α = 2267.18·(R/(4Δz))²`,
`β = 0.16·Δz − 0.11` ([GPD] `_downwash`, cf2x.urdf `dw_coeff_*`) — gives α ≈ 0.84 N at Δz = 0.3 m (3× the weight;
inconsistent with [NS2]) and β < 0 for Δz < 0.69 m, so **do not use it**.
**Recommendation (ASSUMPTION, calibrated to [NS2]):** force on lower drone
`F_z = −A·(T_upper/T_hover)·(0.3/Δz)^1·exp(−Δxy²/(2σ²))`, A = 0.09 N, σ = 0.05 + 0.15·Δz m, active for
0 < Δz < 1.5 m; also add a horizontal-velocity-independent turbulence term later if needed.

### 1.10 Parameter comparison across simulators (for the compare agent)

| param | ours (recommended) | Crazyflow cf2x_P250 | GPD cf2x | L2F crazyflie | firmware |
|---|---|---|---|---|---|
| mass (kg) | 0.0306 | 0.0318 | 0.027 | 0.0306 | 0.029 (CF_MASS, unused by PID) |
| Ixx, Iyy, Izz (1e-6 kg m²) | 14.5, 14.5, 22.5 | 16.8, 16.8, 29.8 | 14, 14, 21.7 | 9.42, 9.64, 17.5 | — |
| rotor xy offset (m) | 0.0325 | 0.0325 | 0.028 | 0.028 | 0.0325 (0.707·0.046) |
| thrust map | V_motor cubic (2.1+) | rpm quadratic (P250) | kf·RPM², kf=3.16e-10 | quadratic in u∈[0,1] | V_motor cubic (2.1+) |
| per-motor max (N) | 0.12 cmd / ~0.11–0.24 physical | 0.12 (thrust_max) | 0.149 (T/W 2.25 @27 g) | 0.110 | 0.12 |
| yaw κ (m) | 0.0070 | 0.0070 (from rpm curves) | km/kf = 7.94e-12/3.16e-10 = 0.0251 (see note) | 0.004665 | 0.006993 |
| motor τ (s) | 0.07 up / 0.09 down | ≈0.11 / 0.11 (rpm, at hover) | 0 | 0.055 / 0.249 | — |
| drag (N s/m) | 0.0135/0.0135/0.0168 | same | Σω-scaled, off unless PYB_DRAG | none | 0 |
| ground effect | ρ=4 Li-form | plugin (μ=2, brushless) | PYB_GND coeff 11.37 | none | — |
| integrator / rate | semi-implicit Euler or RK4 @ 1 kHz (see §1.11) | Euler default @500 Hz (`Integrator.default = euler`, `freq=500`) | PyBullet 240 Hz default (DYN: explicit Euler) | RK4 @ 100 Hz | — |

Note on GPD yaw coefficient: km/kf with both in "per RPM²" units gives 7.94e-12/3.16e-10 = **0.0251 m** — i.e. GPD's
yaw torque per unit thrust is ~3.6× larger than the firmware/Crazyflow κ. (Förster's own thrust-to-torque fit is
`τ = 0.005964552·f + 1.563383e-5`, which is the old firmware default `THRUST2TORQUE 0.005964552` — [FW]
`platform_defaults.h#L81-L83`.) This is a known inconsistency; expect yaw-rate responses to differ vs GPD.

### 1.11 Integration rate (recommendation)

Stiffest dynamics: rate loop (P-gain bandwidth ~100 rad/s with D term), motor lag 0.07 s, gyro LPF 80 Hz, firmware
loop 1 kHz. Run physics at **1 kHz** (same tick as the firmware stabiliser; avoids aliasing between control and
plant), semi-implicit Euler for velocity/position and exponential-map quaternion update for attitude, with
float32 batched arrays (float64 for long-hover battery integration is unnecessary). Exact discretisation of the
first-order motor lag (`w += (1 − exp(−dt/τ))·(w_cmd − w)`) keeps it stable for any dt. 500 Hz would be acceptable for
speed (matches Crazyflow) if the firmware port runs its 1 kHz parts twice per physics step; validate both.

---------------------------------------------------------------------------------------------------------------------

## 2. Firmware stabiliser on the legacy setpoint path (current master)

### 2.1 Packet decode (`crtp_commander_rpyt.c`)

Packet (CRTP port 3 = COMMANDER, channel 0): `struct { float roll; float pitch; float yaw; uint16_t thrust; } packed`
(14 bytes) — [FW] `src/modules/src/crtp_commander_rpyt.c#L49-L55`. cflib packs it as
`struct.pack('<fffH', roll, -pitch, yawrate, thrust)` — **cflib negates pitch** — [CFLIB]
`cflib/crazyflie/commander.py#L75-L97` (x-mode rotation off by default, `_x_mode = False`, L66).

Default modes: `stabilizationModeRoll = ANGLE`, `stabilizationModePitch = ANGLE`, `stabilizationModeYaw = RATE`,
`yawMode = XMODE`, althold/poshold/posSet off (L76-L86). Decoding (L126-L230), for the default modes:

```
MIN_THRUST = uint16(THRUST_MIN / THRUST_MAX * 65535) = 7000         # with battery compensation (L39-L44); else 1000
# [fix-audit 2026-12-04] this is MASTER >= 0be18f4 (2026-09-15). Release 2026.08 (latest release) has
# MIN_THRUST 1000 and sp.thrust = fminf(raw, 60000); see docs/sim.md §3.2 firmware-version table.
if commanderGetActivePriority() == DISABLE: thrustLocked = True     # at boot priority is DISABLE
if pkt.thrust == 0:                     thrustLocked = False        # must send thrust 0 once to unlock
sp.thrust = 0 if (thrustLocked or pkt.thrust < MIN_THRUST) else float(pkt.thrust)
sp.mode.z = sp.mode.x = sp.mode.y = modeDisable
sp.mode.roll = sp.mode.pitch = modeAbs
sp.attitude.roll  = pkt.roll     # deg
sp.attitude.pitch = pkt.pitch    # deg, LEGACY frame (= -cflib pitch)
sp.mode.yaw = modeVelocity
sp.attitudeRate.yaw = -pkt.yaw   # "legacy rate input is inverted" (L219-L220), deg/s
```
No angle or rate limits are applied in the firmware (the client usually limits). The setpoint is pushed with priority
CRTP (2) and timestamped (`commander.c` `commanderSetSetpoint`).

### 2.2 Watchdog, arming, safety (supervisor)

- Auto-arming is default for CF 2.x (no `CONFIG_MOTORS_REQUIRE_ARMING`), idle thrust 0 → motors do not spin at idle
  ([FW] `docs/functional-areas/supervisor/arming.md`; `power_distribution_quadrotor.c#L43-L49, L192-L199`).
- Setpoint age > **500 ms** → `WarningLevelOut`: roll = pitch = 0 (abs), yaw rate = 0, thrust kept
  (`COMMANDER_WDT_TIMEOUT_STABILIZE M2T(500)`, [FW] `src/modules/src/supervisor.c#L58, L481-L484, L625-L635`).
- Setpoint age > **2000 ms** → `ExceptFreeFall` → `Locked`: null setpoint, motors stop, **requires reboot**
  (`COMMANDER_WDT_TIMEOUT_SHUTDOWN M2T(2000)`, `supervisor.c#L59, L485-L487`; `supervisor_state_machine.c` Flying /
  WarningLevelOut / ExceptFreeFall / Locked transitions L195-L335).
- Tumble check (default on): body acc.z (G, specific force) < 0.5 for > 1000 ms, or < −0.2 for > 100 ms → `Crashed`
  → motors stop (`supervisor.c#L311-L357`, thresholds `platform_defaults.h#L150-L172`). In flight this is effectively a
  "specific force along body z < 0.5 g for 1 s" check (thrust/m), i.e. it fires on sustained low thrust or inversion.
  Free fall (|acc| < 0.1 g all axes) resets the timer.
- "Flying" = any motor ratio > idle within the last 2 s (`isFlyingCheck`, L278-L301).
- Low battery: `DEFAULT_BAT_LOW_VOLTAGE 3.2 V`, critical 3.0 V, 5 s to trigger (`platform_defaults_cf2.h#L37-L39`).

Sim implications: env must emit thrust 0 first (or model the lock), apply level-out after 0.5 s without commands,
motor-off after 2 s (episode end), and a crash/motor-cut when thrust/m < 0.5 g for 1 s or the drone is inverted.

### 2.3 Loop rates and sensor pipeline

| item | value | source |
|---|---|---|
| stabiliser main loop | **1000 Hz** (`RATE_MAIN_LOOP`), driven by IMU data-ready | [FW] `stabilizer_types.h#L371`; `stabilizer.c#L289-L385` |
| attitude PID + rate PID | **500 Hz** (`ATTITUDE_RATE`, runs when `step % 2 == 0`) | `stabilizer_types.h#L372, L377`; `controller_pid.c#L85, L119` |
| position/velocity PID (unused on legacy path) | 100 Hz | `stabilizer_types.h#L373` |
| power distribution + battery compensation + motor update | every tick, 1000 Hz | `stabilizer.c#L255-L261, L360-L366` |
| Kalman predict | 100 Hz (`PREDICT_RATE`) | `src/modules/src/estimator/estimator_kalman.c#L119` |
| IMU (BMI088) read | 1000 Hz; gyro ±2000 °/s, ODR 1 kHz BW 116 Hz; accel ±24 g, 1.6 kHz | `src/hal/src/sensors_bmi088_bmp3xx.c#L61-L73, L411-L452` |
| gyro software LPF | 2-pole Butterworth, **fc = 80 Hz @ 1 kHz** (≈2.8 ms group delay) | `sensors_bmi088_bmp3xx.c#L140, L330, L546` |
| accel software LPF | 2-pole, fc = 30 Hz @ 1 kHz | `#L141, L342, L547` |
| PID D-term / attitude LPFs | **disabled by default** (`ATTITUDE_LPF_ENABLE false`, `ATTITUDE_RATE_LPF_ENABLE false`; cutoffs 15 / 30 Hz if enabled); `CONFIG_CONTROLLER_PID_FILTER_ALL` off | `platform_defaults.h#L96-L114`; `src/modules/src/Kconfig#L18-L22` |
| default controller | PID (`CONTROLLER_AUTO_SELECT` → `ControllerTypePID`) | `src/modules/src/controller/controller.c#L14, L46-L48` |
| estimator with Flow deck | Kalman (deck driver `requiredEstimator = StateEstimatorTypeKalman`) | `src/deck/drivers/src/flowdeck_v1v2.c` deck struct |

2-pole LPF (`lpf2pSetCutoffFreq`, [FW] `src/utils/src/filter.c#L74-L108`), direct form II:
```
fr = fs/fc; ohm = tan(pi/fr); c = 1 + 2 cos(pi/4) ohm + ohm^2
b0 = ohm^2/c; b1 = 2 b0; b2 = b0; a1 = 2(ohm^2 - 1)/c; a2 = (1 - 2 cos(pi/4) ohm + ohm^2)/c
apply(x): d0 = x - d1*a1 - d2*a2; y = b0*d0 + b1*d1 + b2*d2; d2 = d1; d1 = d0
fs=1000, fc=80: b0=0.04613180 a1=-1.30728503 a2=0.49181224
fs=1000, fc=30: b0=0.00782021 a1=-1.73472577 a2=0.76600660
```

### 2.4 PID gains, limits (platform cf2 defaults)

[FW] `src/platform/interface/platform_defaults_cf2.h#L95-L130` (identical in pycffirmware's 2022 copy):

| loop | axis | kp | ki | kd | kff | integral limit (on ∫e dt) |
|---|---|---|---|---|---|---|
| rate (°/s in → thrust units out) | roll | 250 | 500 | 2.5 | 0 | 33.3 |
| rate | pitch | 250 | 500 | 2.5 | 0 | 33.3 |
| rate | yaw | 120 | 16.7 | 0 | 0 | 166.7 |
| attitude (° in → °/s out) | roll | 6 | 3 | 0 | 0 | 20 |
| attitude | pitch | 6 | 3 | 0 | 0 | 20 |
| attitude | yaw | 6 | 1 | 0.35 | 0 | 360 |

PID output limit: 0 = none (`DEFAULT_PID_OUTPUT_LIMIT 0.0`, `src/utils/interface/pid.h#L33-L34`). Rate-loop outputs
are saturated to int16 ±32767 (`saturateSignedInt16`, `attitude_pid_controller.c#L46-L55, L141-L154`).
`YAW_MAX_DELTA = 0` (no clamp of yaw setpoint vs. actual), `platform_defaults.h#L118-L120`.

PID update ([FW] `src/utils/src/pid.c#L58-L145`), dt = 1/500 s:
```
e = desired - measured;  if isYaw: wrap e to [-180,180]
outP = kp*e
delta = -(measured - prevMeasured); if isYaw: wrap delta            # derivative on measurement (no kick)
deriv = delta/dt  (lpf2p only if enableDFilter — default off)
outD = kd*deriv
integ = clamp(integ + e*dt, -iLimit, iLimit)                         # iLimit≠0
outI = ki*integ;  outFF = kff*desired
out = outP + outD + outI + outFF                                     # no output clamp (outputLimit=0)
prevMeasured = measured
reset(actual): e=0, prevMeasured=actual, integ=0, deriv=0
```

### 2.5 Controller (controller_pid.c) for the legacy setpoint — port this

State conventions entering the controller ([FW] `controller_pid.c#L74-L180`, `stabilizer_types.h#L178`):
`state.attitude.roll/yaw` = standard ZYX Euler (deg); **`state.attitude.pitch` = −θ (legacy, nose-up positive)**
(Kalman: `.pitch = -pitch*RAD_TO_DEG`, `kalman_core.c#L799-L809`). `sensors.gyro` = body rates FLU in deg/s after the
80 Hz LPF.

```
# persistent: yaw_des, att_des_roll/pitch, rate_des[3], pids (6), actuatorThrust
def controller_pid(sp, gyro, state, step):          # called every 1 kHz tick
    if setpoint mode changed: reinitialize(state)    # reset all PIDs to current attitude, att_des = state
    if step % 2 == 0:                                 # 500 Hz
        if sp.mode.yaw == modeVelocity:
            yaw_des = wrap180(yaw_des + sp.attitudeRate.yaw * 0.002)
        yaw_des = wrap180(yaw_des)
    if step % 2 == 0:
        actuatorThrust = sp.thrust                    # mode.z == disable
        att_des_roll, att_des_pitch = sp.attitude.roll, sp.attitude.pitch
        rate_des.roll  = pidRoll .update(desired=att_des_roll,  measured=state.roll)
        rate_des.pitch = pidPitch.update(desired=att_des_pitch, measured=state.pitch_legacy)
        rate_des.yaw   = pidYaw  .update(desired=yaw_des,       measured=state.yaw, isYaw=True)
        r = sat_int16(pidRollRate .update(rate_des.roll,  gyro.x))
        p = sat_int16(pidPitchRate.update(rate_des.pitch, -gyro.y))   # legacy pitch rate = -gyro.y
        y = sat_int16(pidYawRate  .update(rate_des.yaw,   gyro.z))
        control.roll, control.pitch, control.yaw = r, p, -y          # NOTE yaw negated (L149)
    control.thrust = actuatorThrust
    if control.thrust == 0:
        control.roll = control.pitch = control.yaw = 0
        reinitialize(state); yaw_des = state.yaw                       # yaw setpoint snaps to current yaw
```
Note the "yaw-rate mode" is really yaw-angle control on an integrated yaw setpoint (attitude kp=6) feeding the yaw rate
PID; yaw error can accumulate without bound if the drone cannot follow (YAW_MAX_DELTA=0).

### 2.6 Power distribution (quadrotor, legacy mode)

[FW] `src/modules/src/power_distribution_quadrotor.c#L84-L93`:
```
r = int16(control.roll / 2.0);  p = int16(control.pitch / 2.0)     # truncation toward 0
m1 = thrust - r + p + yaw        # front-right
m2 = thrust - r - p - yaw        # back-right
m3 = thrust + r - p + yaw        # back-left
m4 = thrust + r + p - yaw        # front-left
(stored into int32 "uncapped" per motor; units: 65535 = THRUST_MAX per motor)
```
Sign sanity: +r (want +roll, right-wing-down) lowers right motors M1/M2 ✓; +p (legacy, want nose-up) raises front
M1/M4 ✓; control.yaw = −(yaw PID output), so a positive yaw-torque demand lowers M1/M3 (CCW rotors) ✓.

### 2.7 Battery compensation, capping, motor output

`controlMotors` = powerDistribution → batteryCompensation → powerDistributionCap → motorsSetRatio
([FW] `stabilizer.c#L255-L261`).

```
# batteryCompensation (stabilizer.c#L208-L219), every 1 kHz tick
Vf = Vf + 0.01*(Vbat_measured - Vf)        # Vf initialised 4.2 V; tau = 99.5 ms at 1 kHz
for each motor i:
    pwm_unc[i] = motorsCompensateBatteryVoltage(u[i], Vf)
# motorsCompensateBatteryVoltage (motors.c#L180-L222)
    if Vf < 2.0: return 0
    f = u/65535 * THRUST_MAX                 # N
    if f < THRUST_MIN: return 0              # NOTE: below 12.8 mN the motor is switched OFF (PWM 0)
    V = cubic_inverse(f)                     # Cardano formula, see below
    return 65535 * V / Vf                    # float → int32
# cubic_inverse (exact firmware algebra), with a0..a3 = VMOTOR2THRUST0..3:
    p = -a2/(3 a3);  r = a1/(3 a3)
    q = p^3 + (a2 a1 - 3 a3 (a0 - f)) / (6 a3^2)
    s = sqrt(q^2 + (r - p^2)^3)
    V = cbrt(q + s) + cbrt(q - s) + p
# powerDistributionCap (power_distribution_quadrotor.c#L160-L190)
    hi = max_i pwm_unc[i]
    red = hi - 65535 if hi > 65535 else 0    # shift ALL motors down equally (keeps torques, sacrifices thrust)
    pwm[i] = max(pwm_unc[i] - red, idleThrust=0)   # negative → 0
# motorsSetRatio (motors.c#L702-L753): motor.mX log = pwm[i] (16 bit);
#   hardware duty = (pwm >> 8) / 255   (MOTORS_PWM_BITS = 8, ~328 kHz PWM; motors.h#L45-L50, motors.c#L146-L149)
```
`Vbat_measured` = `pmGetBatteryVoltage()` (battery voltage sampled by the nRF51 power-management MCU and passed over
syslink — it is the **loaded** terminal voltage, so the compensation also cancels sag with ~0.1 s lag)
([FW] `src/hal/src/pm_stm32f4.c#L150, L202-L205`).

Net effect: with a healthy battery the **thrust setpoint (0..65535) is linear in force**: per-motor force ≈
`u/65535 · 0.12 N` (verified by Bitcraze, `docs/functional-areas/battery_compensation.md` "commanded-to-actual thrust
relation is now approximately linear"), until PWM saturates at low battery / high demand.

Physical plant downstream (our sim): `V_motor,i = duty_i · V_bat,terminal`, `f_ss,i = cubic(V_motor,i)` (with the
per-drone randomised plant curve), then the motor lag (§1.5), then ground effect (§1.8).

### 2.8 Whole 1 kHz tick (pseudocode the sim can port)

```
tick += 1
gyro_f = LPF80(gyro_true_deg_s + gyro_noise); acc_f = LPF30(acc_specific_force_g + acc_noise)
state  = estimator_model(...)                          # §4 error model, updated at 100 Hz (hold between)
sp     = latest_setpoint_received(t)                   # from radio model §5
sp     = supervisor_override(sp, age=t - sp.t_rx)      # §2.2 (level-out > 0.5 s, stop > 2 s, tumble)
control = controller_pid(sp, gyro_f, state, tick)      # §2.5
u      = mixer_legacy(control)                         # §2.6
Vf    += 0.01*(Vbat_terminal - Vf)                     # §2.7
pwm    = cap(compensate(u, Vf))                        # §2.7
duty   = (pwm >> 8)/255                                # optional 8-bit quantisation
physics_step(duty, V_bat_terminal, dt=1e-3)            # §1, §6
```

### 2.9 What gym-pybullet-drones' firmware path (CFAviary + pycffirmware) does differently

[GPD @ fb26cc6] `gym_pybullet_drones/envs/CFAviary.py`: `CONTROLLER = 'mellinger'` by default (PID optional,
L21, L156-L163); firmware tick 500 Hz for Mellinger, 1000 Hz for PID (L80); pyb_freq must be a multiple; it calls the
2022 pycffirmware `controllerPid/controllerMellinger` with a hand-made tick (L385-L416); its own Python power
distribution (L633-L652, same legacy mixer signs) with **no battery compensation**, `MIN_PWM = 20000`, `MAX_PWM = 65535`,
then `RPM = 0.2685·PWM + 4070.3` → GPD physics (L104-L107, L244); gyro/acc LPF cutoffs swapped by a bug
(acc gets 80 Hz, gyro gets 30 Hz, L127-L131); state pitch passed in legacy sign (`attitude_t.pitch = -pitch`, L360);
only high-level/full-state commands are exposed (`sendFullStateCmd`, takeoff/land) — no legacy RPYT API, so for
setpoint-level comparison the adapter must write `setpoint` fields directly (mode.roll/pitch = modeAbs, mode.yaw =
modeVelocity, mode.z = modeDisable, thrust in PWM units). Because thrust units differ (PWM vs force), the compare
harness must map our thrust command to the ref's PWM (e.g. hover-matched) and document it.

---------------------------------------------------------------------------------------------------------------------

## 3. cflib (laptop side)

- `Commander.send_setpoint(roll_deg, pitch_deg, yawrate_deg_s, thrust)`: thrust must be 0…0xFFFF
  (ValueError otherwise), packs `<fffH` with **−pitch**, optional x-mode rotation (off by default) — [CFLIB]
  `commander.py#L75-L97`. Docstring: thrust "10001 (next to no power) to 60000 (full power)"; with the current
  firmware anything < 7000 is treated as 0 (§2.1).
- `send_setpoint_manual(roll, pitch, yawrate, thrust_percentage, rate)` (generic commander, `TYPE_MANUAL`) maps
  0–100 % to thrust 10001…60000 and also sends −pitch (L237-L262); not used by our env, listed for completeness.
- `send_stop_setpoint()` sends a stop (motors off) on the generic channel (L111-L118);
  `send_notify_setpoint_stop()` relaxes priority for the high-level commander (L99-L109).
- Recommended rate: the firmware levels out after 500 ms and kills motors after 2 s without setpoints (§2.2); cflib
  examples send every 10 ms (**100 Hz**). Each setpoint replaces the previous one (queue length 1, `commander.c`).
- Logging: `LogConfig(name, period_in_ms)`; cflib uses the v1 START command with period in **10 ms units**
  (`self.period = int(period_in_ms / 10)`, must be 1…254 → **max 100 Hz per block**) — [CFLIB] `log.py#L138-L152,
  L497`. Max payload **26 bytes per block** (`MAX_LEN = 26`, L135-L136; firmware `LOG_MAX_LEN 26`, `log.c#L88`) →
  6 floats, or more with `FP16`/`int16` types; max 16 blocks and 128 variables (`log.py#L417-L418`;
  `log.c#L91-L92`). Each log packet carries a 24-bit ms timestamp (`crtp_log.md`). Firmware also supports
  START_BLOCK_V2 with ms periods (`log.c#L349-L352`), unused by cflib master.
- Typical observation set (2 blocks @100 Hz): `stateEstimate.{x,y,z,vx,vy,vz}` (m, m/s, world), and
  `stateEstimate.{roll,pitch,yaw}` (deg; **pitch inverted**, §10) or `stateEstimateZ.*` compressed (int16 mm, mm/s,
  milli-rad) / quaternion `stateEstimate.q{x,y,z,w}`; `gyro.{x,y,z}` (deg/s); `pm.vbat` (V); `motor.m1..m4` (PWM);
  `controller.cmd_*`. Definitions: [FW] `stabilizer.c#L732-L812`.

---------------------------------------------------------------------------------------------------------------------

## 4. Flow deck v2 and the on-board estimate

### 4.1 Hardware

| item | value | source |
|---|---|---|
| optical flow | PixArt PMW3901, 42° FoV, working range 80 mm–∞, max 7.4 rad/s, needs ≳110 lux on test surfaces | [PMW] |
| ToF | ST VL53L1x, "up to 4 m (under ideal conditions)", "within a few millimeters (depending on surface and light)" | [BZ-FLOW] |
| practical height | **0.2–3.0 m** for the assisted-hover mode (1.0 m for v1) | [BZ-FLOW] getting-started |
| mass / size | 1.6 g, 21×28×4 mm | [BZ-FLOW] |
| failure conditions | low/no texture, plain single colour, black areas (estimate diverges), low light, flying over its own shadow, shiny floor / IR scattering, too high, frequent yaw ("will make the Crazyflie drift"), near walls (ToF sees wall), assumes flat floor | [BZ-FLOW] blog 2023-11-27 + getting-started |

### 4.2 Firmware measurement models

Flow task (`flowdeck_v1v2.c`): loop with `vTaskDelay(10)` → **~100 Hz** (L88); `accpx = −deltaY`, `accpy = −deltaX`
(sensor mounting, L94-L95); outliers |Δ| ≥ 100 counts dropped (L45, L97); measurement std `flowStdFixed = 2.0` counts
(adaptive std off; L73-L77, L100-L114); pushed only if `motion == 0xB0` (L157).

Kalman flow update ([FW] `src/modules/src/kalman_core/mm_flow.c#L31-L100`): with `Npix = 35`, `θpix = 0.71674 rad`,
`FLOW_RESOLUTION = 0.1`, `z_g = max(z_est, 0.1 m)`:
```
predicted_Nx = dt*Npix/θpix * (v_bx * R22 / z_g - ω_y)     # v_b = body-frame velocity, R22 = cos(tilt)
predicted_Ny = dt*Npix/θpix * (v_by * R22 / z_g + ω_x)
measured_N   = dpixel * 0.1,   measurement std = 2.0*0.1
```
At dt = 10 ms one raw count ≙ Δv = 0.2048·z m/s per sample (z in m) → quantisation alone gives σ ≈ 0.059·z m/s per
sample before Kalman smoothing.

ToF (`zranger2.c`, VL53L1x): **medium distance mode, 25 ms timing budget → 40 Hz** (L124-L132); readings ≥ 5 m are
dropped (L54, L140); measurement std model
`σ(d) = 0.0025·(1 + exp(k·(d − 2.5)))`, `k = ln(0.2/0.0025)/(4.0 − 2.5) = 2.921 m⁻¹` → 2.5 mm below ~1.5 m, 5 mm at
2.5 m, 0.2 m at 4 m (L48-L52, L103, L142). Kalman ToF update (`mm_tof.c#L35-L57`): used only if R22 > 0.1;
`predicted = z / cos(max(0, acos(R22) − 7.5°))`.

Kalman parameters: process noise acc_xy 0.5, acc_z 1.0, gyro 0.1 rad/s; initial pos std xy 100 m (unknown), z 1 m;
roll/pitch/yaw attitude reversion 0.001 per 100 Hz step ([FW] `kalman_core_params_defaults.h#L36-L90`). No gyro-bias
or magnetometer state → **yaw is unobservable with Flow deck only** (drifts with gyro bias).
Origin: x = y = 0 at estimator init/reset (takeoff spot), yaw 0 = initial heading ([BZ-FLOW] blog: "(0, 0, 0)
position"); z from ToF is height above the floor directly below.

### 4.3 Observed accuracy (practice)

- Hover with Flow deck v2 (Crazyflie Brushless, Kalman, Crazyswarm2): **position error ≈ ±10 cm** vs ≈1 cm with
  mocap; roll/pitch oscillation ±0.05 rad; Bitcraze staff: "a reasonable gap", their own test "roll/pitch oscillations
  between ±2 degrees with some peaks reaching 3 degrees", flow sensor "probably has a higher latency" — [GH2118].
- Forum anecdotes: > 20 cm drift from start, 20 s hover then wall contact (poor texture); ≤ ~10 cm drift for a 90°
  on-the-spot yaw; lower altitude reduces drift (Bitcraze forum threads t=3218, t=3527; via search, not re-verified).
- No primary source gives drift as % of distance travelled. **ASSUMPTION** (typical for optical-flow dead reckoning):
  1–5 % of distance, dominated by height/scale errors and yaw drift.

### 4.4 Recommended estimator error model (parameterised; most numbers are ASSUMPTIONS calibrated to §4.3)

Work in the takeoff frame (x fwd at takeoff, y left, z up). Per episode sample: velocity scale error
s ~ N(0, 0.03) clipped ±0.08; yaw-drift rate b_ψ ~ N(0, 0.1 °/s) clipped ±0.25 °/s (ASSUMPTION, 2026-12-04, audit-ml
M4 after McGuire's SGBA heading drift of ~0.1 °/s; was N(0, 1 °/min) clipped ±3 °/min); roll/pitch bias
~ N(0, 0.5°) each.

**Update 2026-12-04 (fix-sim-ml, audit-ml M4; ASSUMPTION until calibration flights C1 at 10 s and 30 s, C2):** the
zero-mean OU-only model is a pure √T random walk with no low-frequency term. A slow per-axis velocity bias b_v was
added (OU, τ_b ~ U[5, 30] s, stationary sd σ_b ~ U[0, 8 mm/s] at h ≤ 0.5 m, × max(1, z/0.5) like n_v, started from its
stationary distribution), and the OU σ was scaled by 0.6434 (U[0.00965, 0.0386], nominal 0.0193 m/s) so that the
population-rms 30 s hover drift is unchanged: 13.7 / 27.4 / 54.8 cm per axis at 0.5 / 1 / 2 m (nominal drone 10.4 cm
at 0.5 m). Over a 4 s segment the expected drift falls (4.9 → 3.6 cm at 0.5 m, 19.6 → 14.4 cm at 2 m), because the
bias grows ∝ T and the OU part ∝ √T: the 30 s calibration alone cannot tell the two shapes apart
(`.venv/bin/python -m train.flow_drift`).
```
ψ_err   += b_ψ*dt                                    # yaw estimate error (unobservable)
v_meas   = Rz(ψ_err) @ ((1+s) * v_true_xy) + n_v + max(1, z/0.5)·b_v
                                                     # n_v: OU, σ = 0.0193 m/s·max(1, z/0.5), τ = 0.2 s (was 0.03)
                                                     # b_v: slow OU bias, sd 0-8 mm/s, τ 5-30 s (2026-12-04)
           (+ invalid when z < 0.08 m or z > 3 m or texture-poor region → v_meas held / drifts)
p_est_xy += v_meas*dt                                # → OU-only (pre-2026-12-04) hover random walk
                                                     #   σ ≈ 0.03·sqrt(2·0.2) ≈ 0.019 m/√s → ≈ 0.10 m after 30 s
                                                     #   (matches [GH2118] ±10 cm); OU + bias keeps that 30 s value
z_est    = LP(h_floor_below + N(0, σ_tof(h)), 40 Hz, ~20 ms lag); σ_tof per §4.2 (≥3 mm floor)
vz_est   = d/dt z_est smoothed, σ ≈ 0.02 m/s
rpy_est  = rpy_true + bias + N(0, 0.2°); yaw_est = ψ_true + ψ_err
estimate latency ≈ 10–20 ms behind truth (flow 100 Hz + Kalman 100 Hz) — model as a 1–2-sample delay at 100 Hz
```
Randomisation ranges in §9.

---------------------------------------------------------------------------------------------------------------------

## 5. Radio (Crazyradio PA / 2.0, cflib)

- Round-trip latency PC→CF→PC ≈ **4 ms** (echo test, native Linux), i.e. ≈2 ms one-way; "large variance" from packet
  drops and scheduling on both ends; inside VMs 15–40 ms ([FORUM-LAT]). Native user measurement: 2.99 ms (4 B) /
  4.77 ms (28 B) round trip.
- Link quality metric: each retry −10 %, max 3 retries, typical score 70–100 % ([BZ-LINK]) → packet retries are common,
  residual loss after ARC retries is low in a clean room.
- Downlink is piggy-backed on ACKs: cflib's radio thread sends a packet (or a null 0xFF ping) continuously; after 10
  empty ACKs it waits 10 ms between polls ([CFLIB] `cflib/crtp/radiodriver.py#L633-L652`); disconnect after 100
  consecutive failed packets (`_nr_of_retries = 100`, L64). Firmware radio RX queue is 5 CRTP packets
  (`src/hal/src/radiolink.c#L48-L49`).
- Log data are sampled by a FreeRTOS timer at the block period (10 ms) and sent when the next poll arrives.
- Range > 1 km LoS with Crazyradio PA ([BZ-21P]) — irrelevant indoors.

**Recommended model (partly ASSUMPTION):**
- uplink (setpoint) delay = 3 ms + jitter (|N(0, 1 ms)|), randomise base U[2, 8] ms; iid loss 1 % (U[0, 5 %]),
  optional burst loss (Gilbert–Elliott, mean burst 3 packets); firmware holds the last setpoint and applies the
  0.5 s / 2 s watchdog (§2.2).
- downlink (telemetry) = state sampled at 100 Hz on the CF (sample-and-hold phase random per episode) + 3 ms
  (U[2, 10] ms) transit, loss 1 % (U[0, 5 %]); observation = latest received packet (stale on loss).
- end-to-end action→observable-effect ≈ 10–25 ms in practice (radio + 500 Hz controller + motor lag dominates).

---------------------------------------------------------------------------------------------------------------------

## 6. Battery (stock 250 mAh 1S LiPo)

| item | value | source |
|---|---|---|
| capacity / chemistry | 250 mAh, 1S LiPo, 3.7 V nominal, 15 C max discharge (3.75 A), 2 C charge, 7.1 g, Molex 51005 | [BZ-BAT] |
| flight time | **7 min** (stock 2.1+), charging 40 min | [BZ-21P] |
| firmware SoC table (loaded/rest voltage → charge, used for battery level) | 0 %: 3.00, 10 %: 3.78, 20 %: 3.83, 30 %: 3.87, 40 %: 3.89, 50 %: 3.92, 60 %: 3.96, 70 %: 4.00, 80 %: 4.04, 90 %: 4.10 V (100 % ≈ 4.20 V) | [FW] `src/hal/src/pm_stm32f4.c#L112-L121` |
| low / critical | 3.2 V / 3.0 V (5 s) | [FW] `platform_defaults_cf2.h#L37-L39` |
| sag test (full-thrust burst, motors at high PWM) | good batteries 0.60–0.85 V drop, bad > 1.0 V, pass threshold 0.95 V | [BZ-BATTEST]; current firmware test PWM 40000 for 50 ms (`HEALTH_BRUSHED_*`, `platform_defaults.h#L190-L205`) |
| electrical power vs thrust (2015 Bitcraze, CF2.0 motors, PSU) | total P = V·I ≈ **1.07 W + 23.96 W/N × T_total** (fit to the 16-point table, max residual 0.16 W); electronics idle ≈ 0.24 A | [BZ-PWM] table; fit in §12 |
| apparent supply resistance in 2015 table (PSU + cables) | 0.163 Ω (V = 4.035 − 0.163·I) | [BZ-PWM] |

**Proposed model:**
```
OCV(SoC): piecewise-linear through firmware table points (SoC 0..0.9) + (1.0, 4.20 V)
R_int   = 0.20 Ω nominal (ASSUMPTION; consistent with 0.6–0.85 V sag at 3–4.5 A burst), randomise U[0.12, 0.30]
          (upper end 0.35 → 0.30 on 2026-12-04, audit-ml M5: with η re-centred a healthy FULL pack then hovers at
          ≥ 3.43 V in every draw; ASSUMPTION until calibration flights C4/C5 measure hover vbat)
I_bat   = I_idle + Σ P_i / V_term,  I_idle = 0.25 A (MCU, radio, LEDs, Flow deck),  P_i = k_P · f_i  [W]
k_P     = 24.0 W/N / η, η = 1.10 for 2.1+ props (ASSUMPTION from "up to 15 % improved flight performance" [BZ-21P]),
          randomise η U[1.0, 1.2] centred on 1.10 (k_P ∈ [20.0, 24.0] W/N; a sampling bug centred η on 1.0, so all
          draws were ≥ nominal, until 2026-12-04, audit-ml M5)
V_term  = OCV(SoC) − R_int·I_bat  (solve with previous-step I or the quadratic V² − OCV·V + R(I_idle·V + ΣP) = 0)
SoC    -= I_bat·dt / (3600·C),  C = 0.250 Ah nominal (randomise U[0.20, 0.26] Ah for ageing), initial SoC U[0.75, 1.0]
```
Sanity check: hover thrust 0.300 N → P ≈ 0.25·3.8 + 24/1.1·0.30 ≈ 7.5 W → I ≈ 2.0 A → sag ≈ 0.4 V; 250 mAh lasts
≈ 7.5 min to empty, ≈ 6.5–7 min to the 3.2 V low-battery cutoff ✓ (matches the advertised 7 min).
Thrust at fixed PWM 45000 vs loaded V_bat (2.1+ cubic): 97.8 mN @4.1 V, 92.7 @4.0, 83.4 @3.8, 75.1 @3.6, 67.7 @3.4,
61.1 @3.2 → **−24 % between 4.0 V and 3.4 V** (this is what the firmware compensation cancels until PWM saturates).

---------------------------------------------------------------------------------------------------------------------

## 7. Indoor drafts (sealed room)

No Crazyflie-specific source. Building-ventilation literature: occupied-zone mean air speeds "usually in the range of
0.1–0.5 m/s … usually below 0.35 m/s", turbulence intensity 20–80 %; sedentary-comfort limit ≈ 0.2 m/s with Tu < 30 %;
the ISO 7730 draught model is defined for v < 0.5 m/s and Tu 10–60 % ([ISO7730] sources). A *sealed* room with HVAC
off is at the low end (natural convection 0.02–0.1 m/s, ASSUMPTION).

**Recommendation (ASSUMPTION):** spatially uniform (per room) 3-D OU velocity field, horizontal mean 0 m/s,
σ_h = 0.05 m/s default (configurable up to 0.3), σ_v = 0.5·σ_h, correlation time τ = 3 s (U[1, 10] s); optional slow
spatial variation via a few random Fourier modes with wavelength 1–3 m. Force on drone = drag model §1.6 with
air-relative velocity. At D = 0.0135 N s/m, 0.2 m/s gives 2.7 mN (≈1 % of weight) — small, as intended.

---------------------------------------------------------------------------------------------------------------------

## 8. Reference-sim notes (for ref-setup / compare)

**Crazyflow** ([CFW], `pip install crazyflow`, Python ≥ 3.11, JAX + MuJoCo/MJX):
- `Sim(n_worlds, n_drones, drone=Drone.cf21B_500 (default!), dynamics=Dynamics.default (=first_principles),
  control=Control.default, integrator=Integrator.default (=euler), freq=500, state_freq=100, attitude_freq=500,
  body_rate_freq=500, force_torque_freq=500, device="cpu")` — `crazyflow/sim/sim.py#L82-L135`. **Select the
  `cf2x_P250` drone** (2.1+ props, 250 mAh) for us.
- Dynamics models: `first_principles` (RPM-command rotor model, §1.4/1.5/1.6), `so_rpy`, `so_rpy_rotor`,
  `so_rpy_rotor_drag` (fitted closed-loop attitude models). Integrators: `euler`, `rk4`, `symplectic_euler`
  (`sim/integration.py#L16-L20`).
- Control modes: `state_control` (16-vector [pos, vel, acc, quat xyzw, ω]; Mellinger), `attitude_control`
  ([roll, pitch, yaw] **extrinsic xyz Euler in rad** + collective thrust N), `body_rate_control` ([ωx, ωy, ωz] rad/s +
  thrust N), `force_torque_control` ([thrust N, τx, τy, τz]), `rotor_vel_control` (4 RPM). Body-rate/force-torque/
  rotor-vel require `first_principles` (`sim.py#L125-L127, L199-L245, L700-L732`). With first_principles the attitude
  path is Crazyflow's **Mellinger** port, not the PID — so Crazyflow is a physics reference (level 1) and, via the
  `so_rpy*` models, a reference for the *closed-loop attitude response* identified on real CF flights.
- `so_rpy` P250 closed-loop model: `rpy_ddot = rpy_coef·rpy + rpy_rates_coef·rpy_rate + cmd_rpy_coef·cmd_rpy`,
  roll/pitch (−319.14, −20.85, 263.30), yaw (−284.28, −38.43, 502.58); thrust `= cmd_f_coef·f`, cmd_f_coef 0.983;
  `so_rpy_rotor` adds `ḟ = 17.27(f_cmd − f)`; `so_rpy_rotor_drag` `ḟ = 8.655(...)` + drag (§1.6)
  (`crazyflow/dynamics/so_rpy*/params.toml`). For roll: ωn = √319 = 17.9 rad/s, ζ = 0.58, DC gain 263.3/319.1 = 0.825.
  Euler convention is standard (pitch positive = nose down in FLU), unlike the firmware legacy pitch.
- Plugins (`examples/plugins/`): ground effect (§1.8), downwash, action delay, disturbance, IMU, randomize.

**gym-pybullet-drones** ([GPD]; now Python 3.12):
- `Physics`: `PYB` (PyBullet), `DYN` (explicit Euler own model, no PyBullet step), `PYB_GND`, `PYB_DRAG`, `PYB_DW`,
  `PYB_GND_DRAG_DW` (`utils/enums.py`). Default `pyb_freq = 240`, `ctrl_freq = 240` (`BaseAviary.py#L32-L33`). Motor
  model: instant RPM, `f = kf·RPM²`, `τz = km·RPM²` (§1.4), max RPM from `thrust2weight = 2.25`, `HOVER_RPM =
  sqrt(m g / (4 kf))` (≈14,470 RPM at 27 g).
- Firmware-in-the-loop (`CFAviary`, pycffirmware 2022): see §2.9. Removed from `main` in Aug 2026 → install from
  commit `fb26cc60` (Python ≤3.10 for pybullet wheels as the plan notes) and build pycffirmware (SWIG) separately.
  Default controller there is Mellinger at 500 Hz; PID at 1 kHz needs `CONTROLLER='pid'`.

**L2F / RLtools** ([RLT], `pip install l2f` 2.0.18):
- Motor-level actions in [−1, 1] → mapped to [0, 1] normalised motor command (`action_limit {0,1}`), per-motor
  quadratic thrust curve, asymmetric first-order motor lag, RK4 at **100 Hz** (`SIMULATION_FREQUENCY = 100`,
  `parameters/default.h#L53, L88-L89`; `operations_generic.h` rk4). Crazyflie parameters in §1.10. Domain
  randomisation (when enabled) samples T/W 1.5–5, mass 0.02–5 kg etc. (`default.h#L91-L106`) — far broader than ours.

---------------------------------------------------------------------------------------------------------------------

## 9. Recommended nominal parameters

| parameter | nominal | unit | source | randomisation (per drone/episode) |
|---|---|---|---|---|
| mass | 0.0306 | kg | [BZ-21P] 29 g + Flow deck 1.6 g | U[0.0295, 0.0320] |
| Ixx, Iyy | 1.45e-5 | kg m² | Förster/[LUIS16] (+deck) | ×U[0.8, 1.2] each |
| Izz | 2.25e-5 | kg m² | Förster/[LUIS16] | ×U[0.8, 1.2] |
| rotor offset (x, y) | ±0.0325 | m | [FW] ARM_LENGTH, [CFW] CAD | ×U[0.92, 1.08] |
| rotor plane above CoM | 0.012 | m | [CFW] MJCF | — |
| prop radius R | 0.0235 | m | 47-17 props | — |
| plant thrust curve f(V_motor) | 2.1+ cubic (§1.4) | N | [FW] | scale ×U[0.9, 1.1] per drone + per-motor ×U[0.97, 1.03] |
| firmware compensation curve | 2.1+ cubic, THRUST_MAX 0.12, THRUST_MIN 0.0128176 | N | [FW] | fixed (firmware constant) |
| yaw torque coeff κ | 0.0070 | m | [FW], [CFW] | ×U[0.8, 1.2] |
| motor τ_up | 0.07 | s | [ESCH24], [CFW], [RLT] | U[0.045, 0.12] |
| motor τ_down | 0.09 | s | [ESCH24], [CFW], [RLT] | U[0.06, 0.25] |
| rotor inertia J_r | 2.7e-8 | kg m² | [CFW] prop_inertia | ×U[0.7, 1.3] |
| linear drag D_xy | 0.0135 | N s/m | [CFW] P250 | ×U[0.6, 1.4] |
| linear drag D_z | 0.0168 | N s/m | [CFW] P250 | ×U[0.6, 1.4] |
| ground-effect ρ | 4 | – | [KAN19] (3.4), Li (8.6), [GPD] (≈11) | U[2, 9] |
| gravity | 9.81 | m/s² | — | — |
| battery capacity | 0.250 | Ah | [BZ-BAT] | U[0.20, 0.26] |
| battery R_int | 0.20 | Ω | ASSUMPTION / [BZ-BATTEST]; upper end capped 2026-12-04 (M5), ASSUMPTION until C4/C5 | U[0.12, 0.30] (was U[0.12, 0.35]) |
| battery OCV(SoC) | firmware table | V | [FW] pm_stm32f4.c | offset U[−0.03, +0.03] V |
| initial SoC | 1.0 | – | — | U[0.75, 1.0] |
| idle current | 0.25 | A | [BZ-PWM] (0.24 A at PWM 0) | U[0.2, 0.35] |
| motor power coeff k_P | 21.8 (=24/1.1) | W/N | [BZ-PWM] fit, η ASSUMPTION | η U[1.0, 1.2] centred on 1.10 (bug fixed 2026-12-04) |
| Vbat LPF in firmware | b = 0.01 @1 kHz (τ 0.1 s) | – | [FW] stabilizer.c | fixed |
| PID gains | §2.4 | – | [FW] | fixed (option: ±10 % to mimic tuning variants) |
| gyro noise (BMI088) | 0.1 °/s RMS after LPF (ASSUMPTION) | °/s | — | U[0.05, 0.3]; bias residual N(0, 0.2 °/s) |
| velocity est. noise σ | 0.0193 (×max(1, z/0.5)) OU τ 0.2 s (was 0.03 until 2026-12-04) | m/s | ASSUMPTION calibrated to [GH2118] (30 s total incl. bias) | U[0.00965, 0.0386] (was U[0.015, 0.06]) |
| velocity bias sd σ_b (slow OU, ×max(1, z/0.5)) | 0.0035 | m/s | ASSUMPTION (2026-12-04, audit-ml M4) until C1 at 10 s + 30 s | U[0, 0.008] |
| velocity bias τ_b | 15 | s | ASSUMPTION (2026-12-04) | U[5, 30] |
| velocity scale error | N(0, 0.03), |s| ≤ 0.08 (not "±3 %") | – | ASSUMPTION | — |
| yaw drift rate | N(0, 0.1) (was N(0, 1 °/min)) | °/s | ASSUMPTION (2026-12-04, McGuire SGBA ~0.1 °/s) | clip ±0.25 °/s |
| roll/pitch est. bias / noise | N(0, 0.5) / 0.2 | ° | ASSUMPTION | — |
| ToF σ | 0.0025(1+exp(2.921(d−2.5))) (≥0.003) | m | [FW] zranger2.c | ×U[1, 3] |
| ToF rate / flow rate / Kalman | 40 / 100 / 100 | Hz | [FW] | — |
| flow valid height | 0.08–3.0 | m | [PMW], [BZ-FLOW] | — |
| uplink latency | 3 (+|N(0,1)|) | ms | [FORUM-LAT] | base U[2, 8] |
| downlink latency | 3 + sample-hold of 10 ms log period | ms | [FORUM-LAT], [CFLIB] | base U[2, 10] |
| packet loss (each way) | 1 % | – | ASSUMPTION / [BZ-LINK] | U[0, 5 %] |
| draft σ_h | 0.05 (max 0.3) | m/s | ASSUMPTION / [ISO7730] | U[0, 0.15] |
| draft correlation time | 3 | s | ASSUMPTION | U[1, 10] |
| physics dt | 0.001 | s | §1.11 | — |

---------------------------------------------------------------------------------------------------------------------

## 10. Sign conventions (lock these in tests)

Frames: world = takeoff frame, x forward (initial heading), y left, z up; body = x forward, y left, z up (FLU) — matches
the firmware/Kalman internal convention and `stateEstimate.x/y/z/vx/vy/vz`.

Euler angles: ZYX (yaw ψ about z, then pitch θ about y, then roll φ about x), R = Rz(ψ)Ry(θ)Rx(φ), body→world.
- φ > 0: rotation about +x (forward) → **right side down**, thrust tilts to −y → accelerates to the **right (−y)**.
- θ > 0: rotation about +y (left) → **nose down**, thrust tilts to +x → accelerates **forward (+x)**.
- ψ > 0: counter-clockwise seen from above.
- Body rates ω = (p, q, r) about body x, y, z; `gyro.x/y/z` (deg/s) are these FLU rates.

Firmware/cflib quirks:
1. `stateEstimate.roll = φ`, `stateEstimate.yaw = ψ`, but **`stateEstimate.pitch = −θ`** (legacy CF2 frame, nose-up
   positive) — [FW] `kalman_core.c#L804-L809`, `stabilizer.c#L784-L787`. The quaternion `stateEstimate.q*` is NOT
   inverted.
2. **cflib `send_setpoint(roll, pitch, yawrate, thrust)` with default settings:** roll = φ_des (deg), pitch = θ_des
   (deg, **positive = nose down = fly forward**) because cflib sends −pitch and the firmware's legacy pitch is −θ;
   yawrate = −ψ̇_des (deg/s, **positive = clockwise from above = turn right**) because the firmware negates it
   (`crtp_commander_rpyt.c#L219-L220`). So a joystick-style (roll right, pitch forward, yaw right) command is all
   positive. After `send_setpoint(0, +10, 0, T)`, `stateEstimate.pitch` reads ≈ **−10**.
3. Firmware internals: attitude PID compares sp.pitch (legacy) with −θ; pitch-rate PID uses −gyro.y; yaw-rate PID output
   is negated before the mixer (`controller_pid.c#L142-L149`).
4. Motors: M1 front-right CCW, M2 back-right CW, M3 back-left CCW, M4 front-left CW (viewed from above).
   τx = 0.0325·(−f1 − f2 + f3 + f4), τy = 0.0325·(−f1 + f2 + f3 − f4), τz = κ·(−f1 + f2 − f3 + f4)
   (for positions (+a,−a), (−a,−a), (−a,+a), (+a,+a)). Check: τy = −Σ xᵢfᵢ = −a(f1 − f2 − f3 + f4) ✓.
5. Thrust command: uint16; < 7000 → 0 (motors off) on master, < 1000 → 0 and capped at 60000 on release 2026.08
   [fix-audit]; otherwise per-motor force ≈ thrust/65535·0.12 N (battery compensated); hover ≈ 41,000 for 30.6 g.
6. Crazyflow `attitude_control` uses extrinsic-xyz Euler in rad (pitch positive = nose down, same as θ here) and
   collective thrust in N; quaternions in Crazyflow/scipy are **xyzw** (our common format is wxyz).

---------------------------------------------------------------------------------------------------------------------

## 11. Biggest uncertainties

1. **Motor time constant** for 2.1+ motors/props: 0.055–0.25 s across sources; Bitcraze's own (via Crazyflow) ≈0.11 s
   includes battery-compensation-filter lag. Strongly affects rate-loop stability margins and step response → randomise
   and validate in closed loop (rate step rise time) against real logs if available.
2. **Inertia**: no 2.1+ identification; ±25 % spread between sources.
3. **Arm length**: 0.0325 (firmware/Crazyflow/CAD) vs 0.028 (Förster/GPD/L2F) rotor offset → 16 % roll/pitch authority
   difference.
4. **Yaw torque coefficient** in GPD is ~3.6× larger than firmware/Crazyflow (0.025 vs 0.007 m); L2F/ESCH24 ≈ 0.0047.
5. **Battery internal resistance and 2.1+ power efficiency** — no published measurement; model calibrated to the 7 min
   spec and the sag test.
6. **Flow-deck drift** statistics are anecdotal (±10 cm hover); no distance-proportional drift data. Yaw drift rate is
   an assumption.
7. **Ground effect coefficient** for a 2.1+ (ρ 2–11 in literature).
8. **Radio latency/loss** in the user's room — measure with cflib's link statistics and an echo test once hardware
   is available.
9. Plant thrust curve validity above ~3.2 V motor voltage (only reachable with a fresh battery at high PWM).

---------------------------------------------------------------------------------------------------------------------

## 12. Reproduction snippet (numbers in §1.4 / §6)

```python
c = (-0.02476537915958403, 0.06523793527519485, -0.026792504967750107, 0.006776789303971145)
f = lambda V: c[0] + c[1]*V + c[2]*V**2 + c[3]*V**3
def inv(F, a=c):                                   # firmware Cardano inversion (motors.c#L205-L214)
    p = -a[2]/(3*a[3]); r = a[1]/(3*a[3])
    q = p**3 + (a[2]*a[1] - 3*a[3]*(a[0]-F))/(6*a[3]**2)
    s = (q*q + (r-p*p)**3) ** 0.5
    return np.cbrt(q+s) + np.cbrt(q-s) + p
F = 0.0306*9.81/4                                  # 75.0 mN
V = inv(F)                                         # 2.470 V
cmd = F/0.12*65535                                 # 40,985
pwm = 65535*V/3.8                                  # 42,601
# 2015 table power fit: P_total = 1.0714 + 23.957*T_total[N]  (W)
```
