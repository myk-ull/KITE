"""Simulator registry: how to invoke each adapter (ours and the references) as a subprocess.

Every adapter has the same CLI:  <python> <adapter> [args] --commands in.npz --out out.npz [--override JSON]
and `--print-params` (JSON on the last stdout line, at least "mass" and "g").
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "refs"
OUR_PY = ROOT / ".venv/bin/python"

# ---------------------------------------------------------------------------------------------------------------
# Mode A "matched": our nominal parameters (docs/research.md section 9) pushed into every sim via --override.
# drag_lin / prop_inertia = 0 because gpd and L2F cannot model them (only 0 is consistent across sims).
# motor_tau: a single first-order constant (ours nominal is 0.07 s up / 0.09 s down; override sets both to 0.07).
# ---------------------------------------------------------------------------------------------------------------
MATCHED = {
    "mass": 0.0306,
    "J_diag": [1.45e-5, 1.45e-5, 2.25e-5],
    "arm_xy": 0.0325,
    "km_over_kf": 0.0069928948992470565,
    "motor_tau": 0.07,
    "g": 9.81,
    "drag_lin": [0.0, 0.0, 0.0],
    "prop_inertia": 0.0,
}
# "ours-fast": same as MATCHED but (near-)instant motors, to match gym-pybullet-drones (which has no motor lag) so
# that the closed-loop comparison against the real firmware controller isolates the controller implementation.
FAST_TAU = 0.001
# crazyflie-firmware version for every setpoint-level adapter (RPYT thrust limits + battery-compensation constants);
# must be the same on both sides of a comparison. Default = latest release (what cfclient flashes).
FIRMWARE = "2026.08"
_FW = ["--firmware", FIRMWARE]


@dataclass
class Sim:
    name: str
    cmd: list                     # argv prefix (python + adapter + fixed options)
    levels: tuple                 # ("motor", "setpoint")
    modes: tuple = ("matched", "native")
    tags: tuple = ()              # "ground" -> only ground-effect manoeuvres; "all" -> all manoeuvres
    only_ground: bool = False
    override: dict | None = None  # extra/replacement override keys (applied on top of MATCHED in matched mode)
    native_override: dict | None = None
    role: str = ""
    cwd: Path = ROOT
    env: dict = field(default_factory=dict)

    def override_for(self, mode: str) -> dict | None:
        if mode == "matched":
            d = dict(MATCHED)
            d.update(self.override or {})
            return d
        return dict(self.native_override) if self.native_override else None

    def applies(self, man, mode: str) -> bool:
        if mode not in self.modes or man.level not in self.levels:
            return False
        if self.only_ground and "ground" not in man.tags:
            return False
        return True


def _ref(name, adapter, extra, levels, **kw):
    py = REFS / adapter / ".venv/bin/python"
    return Sim(name, [str(py), str(REFS / adapter / "run.py"), *extra], levels, **kw)


_JAX_ENV = {"XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
            "OMP_NUM_THREADS": "1", "JAX_PLATFORMS": "cpu"}

SIMS: dict[str, Sim] = {
    "ours": Sim("ours", [str(OUR_PY), "-m", "cfsim.adapter", "--extras", "none", *_FW], ("motor", "setpoint"),
                role="cfsim (extras none: no noise/estimator/drafts/radio delay/battery sag/ground effect; drag and rotor "
                     "inertia stay ON natively and are zeroed by the matched override)"),
    "ours-fast": Sim("ours-fast", [str(OUR_PY), "-m", "cfsim.adapter", "--extras", "none", *_FW], ("setpoint",),
                     modes=("matched",), override={"motor_tau": FAST_TAU},
                     role=f"cfsim, matched params but motor_tau = {FAST_TAU} s (to match gpd's instant motors)"),
    "ours-gnd": Sim("ours-gnd", [str(OUR_PY), "-m", "cfsim.adapter", "--extras", '{"ground_effect": true}', *_FW],
                    ("motor", "setpoint"), only_ground=True,
                    role="cfsim with only the ground-effect extra enabled"),
    "crazyflow": _ref("crazyflow", "crazyflow", [*_FW], ("motor", "setpoint"), env=_JAX_ENV,
                      role="Crazyflow 0.4.0 first_principles cf2x_P250, RK4 1 kHz (setpoint: Mellinger attitude ctrl)"),
    "crazyflow-id": _ref("crazyflow-id", "crazyflow", ["--dynamics", "so_rpy_rotor_drag", *_FW], ("setpoint",),
                         modes=("native",), env=_JAX_ENV,
                         role="Crazyflow identified closed-loop model so_rpy_rotor_drag (fitted on real CF flights)"),
    "gpd-pyb": _ref("gpd-pyb", "gpd", ["--physics", "pyb", *_FW], ("motor", "setpoint"),
                    role="gym-pybullet-drones PYB (+ pycffirmware controllerPid at setpoint level)"),
    "gpd-dyn": _ref("gpd-dyn", "gpd", ["--physics", "dyn", *_FW], ("motor", "setpoint"),
                    role="gym-pybullet-drones DYN explicit Euler (+ pycffirmware controllerPid at setpoint level)"),
    "gpd-dmeas": _ref("gpd-dmeas", "gpd", ["--physics", "dyn", "--pid-dterm", "measurement", *_FW], ("setpoint",),
                      modes=("matched",),
                      role="gpd-dyn with pycffirmware patched to derivative-on-measurement (current firmware pid.c); "
                           "diagnostic for the 2021-fork D-on-error difference"),
    "gpd-gnd": _ref("gpd-gnd", "gpd", ["--physics", "pyb_gnd", *_FW], ("motor", "setpoint"), only_ground=True,
                    role="gym-pybullet-drones PYB_GND (analytic ground effect)"),
    "l2f": _ref("l2f", "l2f", [], ("motor",), role="L2F pip default Crazyflie params, 1 ms"),
    "l2f-paper": _ref("l2f-paper", "l2f", ["--model", "paper"], ("motor",), role="L2F paper Crazyflie params, 1 ms"),
}
REF_NAMES = [n for n in SIMS if not n.startswith("ours")]
OUR_NAMES = [n for n in SIMS if n.startswith("ours")]


def available(sim: Sim) -> bool:
    if sim.name.startswith("ours"):
        return (ROOT / "cfsim" / "adapter.py").exists()
    return Path(sim.cmd[0]).exists()


def _env(sim):
    e = dict(os.environ)
    e.update(sim.env)
    e.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    return e


def print_params(sim: Sim, override: dict | None) -> dict:
    argv = [*sim.cmd, "--print-params"]
    if override:
        argv += ["--override", json.dumps(override)]
    r = subprocess.run(argv, capture_output=True, text=True, cwd=sim.cwd, env=_env(sim), timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"{sim.name} --print-params failed ({r.returncode}): {r.stderr[-1500:]}")
    for line in reversed(r.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"{sim.name} --print-params: no JSON in output: {r.stdout[-500:]}")


def run_adapter(sim: Sim, cmd_file: Path, out_file: Path, override: dict | None, timeout=900):
    # --log-substeps: log every physics step (1 kHz) so step-response timing is resolved to 1 ms
    argv = [*sim.cmd, "--commands", str(cmd_file), "--out", str(out_file), "--log-substeps"]
    if override:
        argv += ["--override", json.dumps(override)]
    t0 = time.time()
    r = subprocess.run(argv, capture_output=True, text=True, cwd=sim.cwd, env=_env(sim), timeout=timeout)
    return r.returncode, r.stdout[-2000:], r.stderr[-4000:], time.time() - t0, argv


def file_hash(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, Path):
            h.update(p.read_bytes())
        else:
            h.update(str(p).encode())
    return h.hexdigest()[:16]
