# refs/ — reference quadcopter simulators for validating cfsim

Three independent simulators, each in its own venv, each driven by a thin adapter `refs/<name>/run.py` that reads a
command `.npz` and writes a trajectory `.npz` in one common format, so comparisons run as separate processes.

| adapter | sim | motor level | setpoint level (cflib `send_setpoint`) | venv |
|---|---|---|---|---|
| `crazyflow/run.py` | Crazyflow 0.4.0 (JAX + MuJoCo/MJX, CPU) | yes (`first_principles`, rotor-vel control) | yes, via Crazyflow's **Mellinger** attitude controller or the identified `so_rpy*` closed-loop models (not the firmware PID) | `crazyflow/.venv` (Py 3.12) |
| `gpd/run.py` | gym-pybullet-drones 2.2.0 (learnsyslab main) + pybullet 3.2.7 | yes (PYB / DYN / PYB_GND / PYB_DRAG / PYB_DW / PYB_GND_DRAG_DW) | yes, **real firmware `controllerPid` via pycffirmware** | `gpd/.venv` (Py 3.12) |
| `l2f/run.py` | L2F simulator (`pip install l2f` 2.0.18, RLtools) | yes | no (exits with code 2) | `l2f/.venv` (Py 3.12) |

Smoke test (all adapters, ~25 s): `refs/smoke_test.sh` → must print `ALL OK`.

## Conventions (all adapters convert to these)

Defined in `refs/refcommon.py` (shared, pure NumPy):

- World: x, y horizontal, **z up**, origin = takeoff spot. Body: **FLU** (x forward, y left, z up).
- `quat` = (w, x, y, z), body→world, sign-fixed to w ≥ 0. `rpy` = ZYX Euler (scipy `'xyz'` extrinsic) in rad:
  roll > 0 = right side down, **pitch > 0 = nose down**, yaw > 0 = CCW from above. The firmware's legacy
  `state.attitude.pitch`/`stateEstimate.pitch` = −rpy[1]. `omega` = body rates (rad/s). `vel` = world frame.
- Motor index 0..3 = Crazyflie **M1 front-right (+x,−y), M2 back-right, M3 back-left, M4 front-left**; yaw reaction
  torque of M1/M3 is −z, of M2/M4 +z. All three sims use exactly this order/spin natively (verified by the smoke test).
- **Motor-level unit: per-motor thrust in newtons.** Each adapter converts N → its native input with that sim's own
  thrust curve (Crazyflow: invert `rpm2thrust` quadratic → RPM; gpd: rpm = √(T/KF); L2F: invert the normalised
  thrust polynomial → action), so the same number means the same force everywhere; motor lag stays sim-specific.
- **Setpoint level**: rows `(roll_deg, pitch_deg, yawrate_deg_s, thrust_uint16)` = the **cflib CALLER values**, i.e.
  the arguments of `cf.commander.send_setpoint(roll, pitch, yawrate, thrust)` (NOT the packet: cflib packs
  `roll, -pitch, yawrate, thrust`). Firmware `crtp_commander_rpyt.c` then sets `sp.attitude.pitch = packet.pitch`
  (legacy frame, compared with `state.attitude.pitch = −θ`) and `sp.attitudeRate.yaw = −packet.yaw`. Net:
  **+roll → right side down (φ>0); +pitch → nose DOWN (θ = rpy[1] > 0), accelerate +x; +yawrate → clockwise
  (yaw rate < 0)**. Thrust handling depends on the firmware version, `--firmware` on every setpoint adapter
  (`refcommon.FIRMWARE_VERSIONS`, = `cfsim.firmware.FIRMWARE_VERSIONS`): **2026.08** (default, latest release)
  < 1000 → 0, capped at 60000; **master** (≥ 0be18f4, 2026-09-15) < 7000 (= THRUST_MIN/THRUST_MAX·65535) → 0, no cap;
  **2025.12** like 2026.08 but THRUST_MAX 0.1125 N. `--rpyt-min-thrust compensated|legacy` overrides MIN_THRUST.
  *Fixed 2026-12-04 (fix-audit, docs/audit.md MAJOR-1):* the adapters used 7000 **and** the 60000 cap, a hybrid of
  two firmware versions. NB: these decode/mixer/compensation stages are Python re-implementations by this project
  (only `controllerPid` and `lpf2p` are firmware C code) — see docs/validation.md §1.1.
  *Fixed 2026-12-03 (impl-compare):* gpd previously set `sp.attitude.pitch = +pitch` and Crazyflow `pitch = −rad(pitch)`
  (packet semantics, nose-up for +pitch) and MIN_THRUST was 1000; the smoke test now expects pitch+10 → θ > 0.

### Command file (`.npz`)
`level` ("motor"|"setpoint"), `dt_cmd` (s, zero-order hold), `commands` (T,4), `init_pos`, `init_vel` (world),
`init_rpy` (rad), `init_omega` (body rad/s), optional `motor_init` (4,) N — initial rotor state for sims with rotor
dynamics (default: the first motor command; setpoint level: per-motor thrust of the first thrust command).
Write one with `refcommon.save_commands(path, level, dt_cmd, commands, init_pos=..., ...)`.

### Output file (`.npz`)
T+1 samples at t_k = k·dt_cmd (k = 0..T; `--log-substeps` logs every physics step instead):
`t, pos, vel, quat (wxyz), rpy, omega (body), motor` (actual per-motor thrust N after the sim's motor model),
`motor_cmd` (commanded per-motor thrust N), `meta` (JSON string: sim, version, commit, physics mode, rates, all
params, override, frames, conversions, floor model, wall time) + extras (`rpm`, `pwm`, `cmd`, `ctrl`, `action`, ...).

### Common CLI
```
<venv>/bin/python refs/<sim>/run.py --commands in.npz --out out.npz [options]
<venv>/bin/python refs/<sim>/run.py --print-params            # JSON: mass, g, full native params
--override '{"mass":0.0318,"J_diag":[1.68e-5,1.68e-5,2.98e-5],"arm_xy":0.03253,"km_over_kf":0.007,
             "motor_tau":0.03,"g":9.81,"drag_lin":[0,0,0],"prop_inertia":0}'   # or a .json path
```
`--override` lets level-1 comparisons run every sim with *our* parameters. Support: Crazyflow all keys
(first_principles); gpd mass, J_diag, km_over_kf, g (+ arm_xy only in DYN; motor_tau/drag/prop_inertia ignored,
recorded in `meta.override`); L2F all except drag/prop_inertia (must be 0). With matched params and
`drag_lin=0, prop_inertia=0`, Crazyflow and L2F agree to ~1e-4 and gpd-DYN to ~1 % on a 0.5 s aggressive
manoeuvre (0.5 m/s, tilted, spinning start + differential-thrust pulse → 58° roll; gpd differs by its instant motors
and explicit Euler); gpd-PYB differs more because its rotor arm (0.028 m) can't be overridden.

## Per-sim details

### Crazyflow (`crazyflow/run.py`)
- Options: `--drone cf2x_P250` (default; CF2.x with **2.1+ "plus" props**, 250 mAh — the closest to our CF 2.1+),
  `cf2x_L250` (legacy props), `cf2x_T350` (thrust upgrade), `cf21B_500` (CF 2.1 Brushless);
  `--dynamics first_principles|so_rpy|so_rpy_rotor|so_rpy_rotor_drag`; `--integrator rk4` (Crazyflow default is
  `euler`); `--freq 1000` (Crazyflow default 500); `--attitude-freq 500`; `--x64` (default on).
- Control modes in Crazyflow: `state` (Mellinger position, 16-dim full state), `attitude` [roll, pitch, yaw, F_N]
  (default), `body_rate` [wx, wy, wz, F], `force_torque` [F, tx, ty, tz], `rotor_vel` [4× RPM]. body_rate /
  force_torque / rotor_vel require `first_principles`. Controllers run at their own sub-rates inside each physics step
  (state 100 Hz, attitude/body-rate/force-torque 500 Hz defaults).
- Physics: `first_principles` = Newton-Euler with quadratic rpm→thrust/torque curves, asymmetric rotor dynamics
  (`rotor_dyn_coef`), linear body drag (`drag_matrix`), propeller gyroscopic terms. `so_rpy*` = system-identified
  2nd-order closed-loop attitude response to [r,p,y,F] commands (fitted on real Crazyflies flying the firmware), with
  optional thrust lag and drag. No ground effect; floor = clip z ≥ −1 mm and zero velocity.
- State in/out: `sim.data.states.{pos, quat (xyzw), vel, ang_vel (body), rotor_vel (RPM)}`, shape (worlds, drones, ·);
  adapter sets them with `data.replace(...)` after `sim.reset()`. Frames already match ours (only quat reorder).
- Setpoint mapping (documented approximation, **not the firmware PID**): roll = rad(roll), pitch = +rad(pitch),
  yaw_sp = init_yaw + Σ(−rad(yawrate)·dt_cmd), F = 4·0.12·rpyt(u16)/65535 N.
- Note: so_rpy* hover needs ~1–2 % more thrust than m·g (identified `cmd_f_coef` ≈ 0.98–0.99).

### gym-pybullet-drones + pycffirmware (`gpd/run.py`)
- `--physics pyb|dyn|pyb_gnd|pyb_drag|pyb_dw|pyb_gnd_drag_dw`, `--pyb-freq 1000` (default; one env step per physics
  step; firmware tick every 1 ms), `--damping zero|native`, `--fw-chain current|cfaviary`, `--vbat 3.8`.
- Model: `assets/cf2x.urdf` (m = 0.027 kg, J = diag(1.4, 1.4, 2.17)e-5, KF = 3.16e-10 N/rpm², KM = 7.94e-12
  (KM/KF = 0.0251 m), arm 0.0397 m (rotors at ±0.028, ±0.028), thrust2weight 2.25 → MAX_RPM 21702, max 0.149 N per
  motor, g = **9.8**). No motor dynamics (rpm applied instantly).
  PYB: forces at prop links + z torque, pybullet integrates (semi-implicit Euler) incl. ground contact (cylinder
  r = 6 cm, h = 2.5 cm). DYN: explicit Euler in Python, no contact. GND: per-prop thrust ×
  GND_EFF_COEFF·(r_prop/(4h))² (h clipped ≥ 3.8 cm). DRAG: −DRAG_COEFF·Σω_rotor·v (rpm-dependent, ≈0.21 s⁻¹ at
  hover). DW: downwash from drones above.
- **pybullet default damping**: pybullet applies 0.04 linear+angular multibody damping that gpd never removes
  (`native` → ~7 %/s decay of velocity *and* body rates; measured 1.0 → 0.857 m/s in 2 s). The adapter removes it by
  default (`--damping zero`); use `native` only to reproduce stock gpd behaviour.
- Native frames: z-up world, quat xyzw, pybullet base angular velocity is **world-frame** → adapter converts with Rᵀ;
  body FLU, prop0..3 = M1..M4.
- **Setpoint level = real firmware controller code**: `pycffirmware` (learnsyslab/pycffirmware @ d8fe657, firmware
  fork of bitcraze master ~2021-01) `controllerPid` at a 1 kHz tick (attitude + rate PID at 500 Hz), fed
  ground-truth state (no Kalman estimator) and gyro = true body rate through the firmware's lpf2p (80 Hz), acc
  through lpf2p (30 Hz). Legacy RPYT decode as in the firmware (input = cflib caller values, so
  `sp.attitude.pitch = −pitch`, `sp.attitudeRate.yaw = −yawrate`, MIN_THRUST / cap of `--firmware`, Python
  re-implementation — pycffirmware has no RPYT decoder). A zero-thrust tick before start releases the thrust
  lock and aligns `attitudeDesired.yaw` with the initial yaw (like the real unlock packet).
  Mixer (`--fw-chain current`, default): current firmware legacy power distribution (int16 r/2, p/2, ±yaw),
  CF2.1+ battery compensation (VMOTOR2THRUST cubic, THRUST_MAX 0.12 N; firmware 2026.08) at `--vbat`, highest-motor
  capping; the motor then makes thrust = cubic(vbat·PWM/65535) — i.e. ≈ u16/65535·0.12 N per motor — fed to gpd as
  rpm = √(T/KF). `--fw-chain cfaviary` reproduces the removed gpd `CFAviary` chain (2021 quadratic battery comp at
  3.0 V, PWM clipped to [20000, 65535], rpm = 0.2685·PWM + 4070.3); it hovers at u16 ≈ 26.6k vs ≈ 36k (current).
  Outputs extra `pwm`, `rpm`, `ctrl` (control_t roll, pitch, yaw, thrust) and `cmd`.
- `--pid-dterm error|measurement` (default `error` = pycffirmware as built). `measurement` imports a patched copy
  `gpd/pycffirmware_dmeas/` whose `src/modules/src/pid.c` differentiates the **measurement** (with ±180° wrap; the
  `prevError` field holds the previous measurement, NAN after reset) as current firmware does, instead of the 2021
  fork's derivative on **error**. Built like the original: `rsync -a --exclude .git pycffirmware/ pycffirmware_dmeas/`,
  patch `pid.c`, then the same `make` command in `pycffirmware_dmeas/wrapper`. Used by the compare harness as
  `gpd-dmeas` to attribute the yaw-rate difference (yaw kd = 0.35 on error = feed-forward kick on setpoint ramps).
- The gpd `CFAviary`/`cf.py` (pycffirmware example) was **removed upstream** in commit d01d268 (2026-08-15,
  "drop cf sitl"); a copy of the last version is kept for reference in `gpd/legacy_cf/` (not used; it has bugs:
  gyro = finite-differenced Euler angles, swapped LPF cutoffs). The adapter re-implements the loop instead.

### L2F (`l2f/run.py`)
- `--model l2f` (pip default Crazyflie entry: m = 0.0306, J = diag(9, 10, 17)e-6, thrust = 0.003525 + 0.014373u +
  0.09223u² N per motor (u = normalised rpm ∈ [0,1], max 0.110 N), torque const 0.004665 m, rotor τ_up 0.0555 s /
  τ_down 0.2494 s, rotors at ±0.028). Its `hovering_throttle_relative` = 0.726 is inconsistent with that mass (actual
  hover u ≈ 0.806, i.e. thrust-to-weight only 1.47).
  `--model paper` (learning-to-fly repo / paper: m = 0.027, J = diag(3.85, 3.85, 5.97)e-6, thrust = 3.16e-10·rpm²,
  rpm ≤ 21702, torque const 0.005965 m, τ = 0.15 s).
- `--dt 0.001` (L2F trains at 0.01). Native frames: z-up, quat wxyz, linear velocity world, angular velocity body
  (verified numerically). No ground/floor, no drag, float32 internally.

## (Re)creating the venvs (exact commands, from `/Users/ezo/cfsim/refs`)

Tooling: `uv` 0.13.5, Python 3.12.15 (uv-managed), Xcode clang 21. No Homebrew packages were needed: **swig and
cmake/ninja come from PyPI wheels** inside the venvs.

```bash
cd /Users/ezo/cfsim/refs
# --- Crazyflow (wheel from PyPI, ~70 s) ------------------------------------------------------
uv venv --python 3.12 crazyflow/.venv
uv pip install --python crazyflow/.venv/bin/python crazyflow==0.4.0
git clone https://github.com/utiasDSL/crazyflow crazyflow/src && git -C crazyflow/src checkout 0.4.0   # source/docs only

# --- gym-pybullet-drones + pycffirmware (~1 min) ---------------------------------------------
uv venv --python 3.12 gpd/.venv
CFLAGS="-Dfdopen=fdopen" uv pip install --python gpd/.venv/bin/python --no-cache pybullet==3.2.7   # sdist build, ~50 s
git clone https://github.com/learnsyslab/gym-pybullet-drones gpd/src && git -C gpd/src checkout 781e4340
uv pip install --python gpd/.venv/bin/python --no-deps -e gpd/src
uv pip install --python gpd/.venv/bin/python numpy scipy transforms3d gymnasium matplotlib pillow pettingzoo setuptools swig
git clone --recursive https://github.com/learnsyslab/pycffirmware gpd/pycffirmware   # @ d8fe657
(cd gpd/pycffirmware/wrapper && PATH=$PWD/../../.venv/bin:$PATH \
  CFLAGS="-DPyString_Check=PyUnicode_Check -DPyInt_Check=PyLong_Check -include controller_pid.h -include controller_mellinger.h" \
  make CSW_PYTHON=python CC=clang)                                                    # ~4 s
echo "$PWD/gpd/pycffirmware/wrapper" > gpd/.venv/lib/python3.12/site-packages/pycffirmware_wrapper.pth
# (torch / stable-baselines3 from gpd's pyproject are only for its RL examples and are NOT installed)

# --- L2F (sdist builds a pybind11 extension, ~20 s) ------------------------------------------
uv venv --python 3.12 l2f/.venv
uv pip install --python l2f/.venv/bin/python l2f==2.0.18 numpy cmake ninja

# --- L2F paper training code (C++; for the "learning to fly in seconds" benchmark) -----------
git clone https://github.com/arplaboratory/learning-to-fly l2f/learning-to-fly     # @ d07592d
cd l2f/learning-to-fly
git submodule update --init -- external/rl_tools                                   # rl_tools @ 3a612e2
(cd external/rl_tools && git submodule update --init -- external/cli11 external/json)
sed -i '' 's/^set(RL_TOOLS_ENABLE_BOOST_BEAST ON)/option(RL_TOOLS_ENABLE_BOOST_BEAST "ui target (needs Boost)" ON)/' CMakeLists.txt
PATH=../.venv/bin:$PATH cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
   -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DRL_TOOLS_ENABLE_BOOST_BEAST=OFF
PATH=../.venv/bin:$PATH cmake --build build --target training_benchmark training_headless   # ~3 s, Accelerate BLAS
./build/src/training_benchmark        # prints "Training took: ~14.5s"
cd ../hover_eval && ./build.sh && ./train_and_eval 0 out/seed0      # train + evaluate hover (see below)
```
Patches/workarounds needed on this Mac: pybullet has no macOS wheels (sdist build OK on 3.12 with the `fdopen`
CFLAGS); pycffirmware's SWIG wrapper uses Py2 `PyString_Check/PyInt_Check` and implicit declarations that clang 21
rejects (fixed with the CFLAGS above, no source edits) and its `setup.py` uses `distutils` (provided by setuptools'
shim; `pip install -e` fails, hence the `.pth`); learning-to-fly hard-requires Boost for its UI target (CMake option
patch above) and its bundled nlohmann-json needs `CMAKE_POLICY_VERSION_MINIMUM=3.5` with CMake 4.

## L2F "learning to fly in seconds" on the M5 Max
- `training_benchmark` (paper config, TD3, 300k env steps, single thread, Accelerate): **14.4–14.5 s** (3 runs; paper:
  18 s on an M1 MacBook Pro). 9 seeds in parallel: ~20.4 s each.
- `l2f/hover_eval/train_and_eval <seed>` = same training + deterministic evaluation in the L2F eval env (paper
  Crazyflie model, 100 Hz): from a rest at the target, 10 s: **all 10 seeds hover stably** (tilt < 0.6°, no
  termination) but with a steady position offset of 5–49 cm (median ≈ 0.19 m; 4/10 seeds < 10 cm). From 100 random
  initial states (up to 90° tilt) per seed: 3–30 terminate; best seed recovers 56/100 to < 10 cm.
  Logs: `logs/l2f_training_headless.log`, `l2f/hover_eval/out/seed*.log`, trajectories `out/seed*/hover_traj.csv`.

## Files
```
refs/refcommon.py        shared I/O, conventions, firmware constants, rotations
refs/smoke_test.sh/.py   hover + sign-convention test through every adapter
refs/crazyflow/run.py    refs/gpd/run.py    refs/l2f/run.py      adapters
refs/l2f/hover_eval/     train_and_eval.cpp + build.sh (L2F training time + hover check)
refs/gpd/legacy_cf/      last upstream CFAviary.py / cf.py (reference only)
refs/logs/               install/training/smoke logs
```

Our only change to a third-party repo, the `pycffirmware_dmeas` derivative-on-measurement variant, is saved as
`gpd/pid_dmeas.patch` (apply to `pycffirmware_dmeas/src/modules/src/pid.c` after the rsync above). The cloned
repos themselves are not in git (see `.gitignore`).
