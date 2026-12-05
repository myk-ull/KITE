"""Cross-sim closed-loop harness (plan-mlp.md step 5b): conventions, metrics, cases, sign checks in every sim.

The reference-sim tests run the refs venvs as subprocesses and are skipped when a venv is missing."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "refs"))
import closed_loop_common as cl  # noqa: E402

from compare import xsim, xsim_cases  # noqa: E402

HOVER_U16 = 41000          # ~ 30.6 g hover on firmware 2026.08 (0.0306*9.81/4/0.12*65535 = 40 950)
REF_RUNS = {
    "crazyflow": ("crazyflow", [], xsim.JAX_ENV),
    "gpd-dyn": ("gpd", ["--physics", "dyn", "--workers", "1"], {}),
}


def _have(sub):
    return (ROOT / "refs" / sub / ".venv" / "bin" / "python").exists()


def _case_file(tmp_path, targets, seg_s, name="cases.json"):
    d = {"version": 1, "seed": 0, "seg_s": seg_s, "cmd_hz": 100, "start": [0, 0, 1.0],
         "cases": [{"id": i, "start": [0.0, 0.0, 1.0], "start_yaw": 0.0, "targets": t} for i, t in enumerate(targets)]}
    p = tmp_path / name
    p.write_text(json.dumps(d))
    return p, d


def _run_ref(sim, cases, policy, out, extra=()):
    sub, args, env_extra = REF_RUNS[sim]
    py = ROOT / "refs" / sub / ".venv" / "bin" / "python"
    argv = [str(py), str(ROOT / "refs" / sub / "closed_loop.py"), "--cases", str(cases), "--policy", policy,
            "--out", str(out), *args, *extra]
    r = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, **env_extra),
                       timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return np.load(out)


# ---------------------------------------------------------------------------------------------------------------
def test_build_log_conventions():
    # nose down (theta > 0) -> legacy log pitch negative; yaw wrapped to [-180, 180); gyro passed through in deg/s
    log = cl.build_log([[1, 2, 3]], [[0.1, 0.2, 0.3]], [[np.radians(10), np.radians(5), np.radians(190)]],
                       [[1, 2, 3]])
    assert log.shape == (1, 13)
    np.testing.assert_allclose(log[0, :6], [1, 2, 3, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(log[0, 6:9], [10, -5, -170], atol=1e-9)
    np.testing.assert_allclose(log[0, 9:12], [1, 2, 3])
    assert log[0, 12] == cl.VBAT_CONST
    assert len(cl.LOG_FIELDS) == 13


def test_log_matches_cfsim_obs():
    """build_log on cfsim truth reproduces CFEnv's perfect-estimate obs (extras none) field by field."""
    from cfsim.env import CFEnv
    env = CFEnv(4, seed=3, extras="none", randomize=False, spawn="air", spawn_yaw=0.0, auto_reset=False)
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(30):
        obs, *_rest, info = env.step(np.column_stack([rng.uniform(-5, 5, (4, 2)), rng.uniform(-30, 30, 4),
                                                      np.full(4, HOVER_U16)]))
    tr = info["truth"]
    pos = tr["pos"] - info["truth"]["takeoff_pos"]
    mine = cl.build_log(pos, tr["vel"], tr["rpy"], obs[:, 9:12])
    np.testing.assert_allclose(mine[:, 6:9], obs[:, 6:9], atol=0.5)   # obs sampled up to 1 tick earlier
    np.testing.assert_allclose(mine[:, :3], obs[:, :3], atol=0.01)


def test_telemetry_delay_and_noise():
    tel = cl.Telemetry(1, delay_steps=1)
    tel.reset(np.zeros((1, 13)))
    a = tel.push(np.ones((1, 13)))
    b = tel.push(2 * np.ones((1, 13)))
    assert (a == 0).all() and (b == 1).all()
    tel0 = cl.Telemetry(1, delay_steps=0)
    tel0.reset(np.zeros((1, 13)))
    assert (tel0.push(np.ones((1, 13))) == 1).all()
    teln = cl.Telemetry(1000, delay_steps=0, noise=1.0, seed=1)
    teln.reset(np.zeros((1000, 13)))
    x = teln.push(np.zeros((1000, 13)))
    np.testing.assert_allclose(x.std(0), cl.NOISE_SIGMA, rtol=0.1)


def test_segment_metrics():
    seg, K = 400, 800
    tg = np.zeros((K + 1, 3))
    pos = np.zeros((K + 1, 3))
    pos[:, 0] = 1.0
    pos[150:300, 0] = 0.05          # 1.5 s inside (segment 0 success, reached at 1.5 s)
    pos[500:590, 0] = 0.0           # segment 1: only 0.9 s inside -> fail
    ms = cl.segment_metrics(pos, tg, K, -1, seg, rule="any")   # harness's original "any 1-s run" rule
    assert [m["success"] for m in ms] == [True, False]
    # pre-registered rule (default since 2026-12-04, audit-ml m1): the 1.0 s must END the segment
    ms_last = cl.segment_metrics(pos, tg, K, -1, seg)
    assert [m["success"] for m in ms_last] == [False, False] and ms_last[0]["success_any"]
    assert ms[0]["time_to_target"] == pytest.approx(1.5)
    assert ms[1]["max_hold_s"] == pytest.approx(0.9)
    pos[600:800, 0] = 0.0           # now segment 1 holds 2 s until its end ...
    assert cl.segment_metrics(pos, tg, K, -1, seg)[1]["success"]
    assert cl.segment_metrics(pos, tg, K, -1, seg, rule="any")[1]["success"]
    ms = cl.segment_metrics(pos, tg, K, 700, seg, rule="any")   # ... but crashes at 7 s -> fail
    assert [m["success"] for m in ms] == [True, False] and ms[1]["crashed"]
    ms = cl.segment_metrics(pos, tg, K, 700, seg)
    assert [m["success"] for m in ms] == [False, False] and ms[1]["crashed"]


def test_detect_crash():
    z = np.zeros((1, 3))
    assert cl.detect_crash([[0, 0, 1]], z, z)[0] == 0
    assert cl.CRASH_NAMES[cl.detect_crash([[0, 0, 1]], z, [[np.radians(85), 0, 0]])[0]] == "tilt"
    assert cl.CRASH_NAMES[cl.detect_crash([[0, 0, 0.005]], [[0, 0, -1.0]], z)[0]] == "floor"
    assert cl.CRASH_NAMES[cl.detect_crash([[0, 0, 0.005]], [[0, 0, -0.1]], z)[0]] == "landed"
    assert cl.CRASH_NAMES[cl.detect_crash([[2.95, 0, 1]], z, z)[0]] == "bounds"
    assert cl.CRASH_NAMES[cl.detect_crash([[0, 0, 2.98]], z, z)[0]] == "ceiling"


def test_cases_deterministic_and_valid():
    a, b = xsim_cases.make_cases(), xsim_cases.make_cases()
    assert a == b and len(a["cases"]) >= 64
    assert {len(c["targets"]) for c in a["cases"]} == {1, 2, 3}
    for c in a["cases"]:
        prev = np.array(c["start"])
        for t in c["targets"]:
            t = np.array(t)
            assert np.all(np.abs(t[:2] - np.array(c["start"][:2])) <= 1.5)
            assert 0.3 <= t[2] <= 2.0
            assert np.linalg.norm(t - prev) <= 2.5 + 1e-6
            prev = t


# ---------------------------------------------------------------------------------------------------------------
SIGN_CASES = [("const:0,6,0,41000", "x", +1), ("const:6,0,0,41000", "y", -1)]


@pytest.mark.parametrize("sim", list(REF_RUNS))
def test_sign_conventions_in_refs(sim, tmp_path):
    """cflib +pitch -> nose down, log pitch < 0, moves +x; +roll -> log roll > 0, moves -y; +yawrate -> yaw < 0."""
    if not _have(REF_RUNS[sim][0]):
        pytest.skip(f"refs/{REF_RUNS[sim][0]}/.venv missing")
    cases, _ = _case_file(tmp_path, [[[0, 0, 1.0]]], 0.5)
    for pol, ax, sgn in SIGN_CASES:
        d = _run_ref(sim, cases, pol, tmp_path / f"{sim}_{ax}.npz", ["--delay", "0"])
        i = "xyz".index(ax)
        k = int(d["n_steps"][0])
        assert sgn * d["pos"][0, k, i] > 0.05, (pol, d["pos"][0, k])
        if ax == "x":
            assert d["rpy"][0, k, 1] > 0 and d["log"][0, k, 7] < -2    # theta > 0 (nose down), legacy log < 0
        else:
            assert d["rpy"][0, k, 0] > 0 and d["log"][0, k, 6] > 2
    d = _run_ref(sim, cases, "const:0,0,40,41000", tmp_path / f"{sim}_yaw.npz", ["--delay", "0"])
    assert d["log"][0, int(d["n_steps"][0]), 8] < -3                     # +yawrate = clockwise


def test_sign_conventions_in_cfsim(tmp_path):
    _, cs = _case_file(tmp_path, [[[0, 0, 1.0]]], 0.5)
    for pol, ax, sgn in SIGN_CASES:
        out = xsim.run_cfsim(cs, pol, tmp_path / f"cf_{ax}.npz", False, "none", True, delay=0)
        d = np.load(out)
        k = int(d["n_steps"][0])
        assert sgn * d["pos"][0, k, "xyz".index(ax)] > 0.05


def _policy():
    return "expert" if (ROOT / "runtime" / "expert.py").exists() else "standin"


@pytest.mark.parametrize("sim", list(REF_RUNS))
def test_closed_loop_two_cases(sim, tmp_path):
    if not _have(REF_RUNS[sim][0]):
        pytest.skip(f"refs/{REF_RUNS[sim][0]}/.venv missing")
    cases, cs = _case_file(tmp_path, [[[0.5, -0.3, 1.2]], [[-0.4, 0.4, 0.8]]], 4.0)
    d = _run_ref(sim, cases, _policy(), tmp_path / f"{sim}.npz")
    assert (d["crash_step"] < 0).all()
    for i in range(2):
        ms = cl.segment_metrics(d["pos"][i], d["target"][i], int(d["n_steps"][i]), int(d["crash_step"][i]), 400)
        assert ms[0]["success"], ms
    meta = json.loads(str(d["meta"]))
    assert meta["mass"] == pytest.approx(cl.MATCHED_MASS) and meta["delay_steps"] == 1


def test_closed_loop_cfsim_two_cases(tmp_path):
    _, cs = _case_file(tmp_path, [[[0.5, -0.3, 1.2]], [[-0.4, 0.4, 0.8]]], 4.0)
    out = xsim.run_cfsim(cs, _policy(), tmp_path / "cf.npz", False, "none", True)
    d = np.load(out)
    np.testing.assert_allclose(d["pos"][:, 0], [[0, 0, 1.0]] * 2, atol=1e-9)    # exact placement
    for i in range(2):
        ms = cl.segment_metrics(d["pos"][i], d["target"][i], int(d["n_steps"][i]), int(d["crash_step"][i]), 400)
        assert ms[0]["success"], ms


def test_refs_venvs_need_nothing_extra():
    """runtime/ must be importable from the refs venvs with numpy only (policy loaded by file path)."""
    for sub in ("crazyflow", "gpd"):
        if not _have(sub):
            continue
        py = ROOT / "refs" / sub / ".venv" / "bin" / "python"
        code = ("import sys; sys.path.insert(0, 'refs'); import closed_loop_common as cl; "
                f"p, m = cl.load_policy('{_policy()}', 2); import numpy as np; "
                "a = p.act(np.tile([0,0,1,0,0,0,0,0,0,0,0,0,3.8], (2,1)), np.tile([0,0,1.2], (2,1))); "
                "assert a.shape == (2, 4); assert 'cfsim' not in sys.modules and 'numba' not in sys.modules; "
                "print('ok')")
        r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=120)
        assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]


def _fake_student(path):
    """Tiny random MLP in the runtime/mlp.py export format (exercises the student path, not a real policy)."""
    from runtime import obs
    r = np.random.default_rng(0)
    sz = [obs.OBS_DIM, 16, 4]
    d = {}
    for i in range(2):
        d[f"W{i}"] = (r.standard_normal((sz[i], sz[i + 1])) * 0.01).astype(np.float32)
        d[f"b{i}"] = np.zeros(sz[i + 1], np.float32)
    d.update(obs_mean=np.zeros(obs.OBS_DIM, np.float32), obs_std=np.ones(obs.OBS_DIM, np.float32),
             act_scale=obs.ACTION_SCALE, act_offset=obs.ACTION_OFFSET, out_margin=np.array(0.0),
             activation=np.array("tanh"), obs_spec_version=np.array(obs.OBS_SPEC_VERSION),
             obs_dim=np.array(obs.OBS_DIM), meta=np.array("{}"))
    np.savez(path, **d)
    return path


def test_student_npz_loads_in_refs_venvs(tmp_path):
    if not (ROOT / "runtime" / "mlp.py").exists():
        pytest.skip("runtime/mlp.py not there yet")
    f = _fake_student(tmp_path / "fake.npz")
    for sub in ("crazyflow", "gpd"):
        if not _have(sub):
            continue
        py = ROOT / "refs" / sub / ".venv" / "bin" / "python"
        code = ("import sys; sys.path.insert(0, 'refs'); import closed_loop_common as cl; import numpy as np; "
                f"p, m = cl.load_policy({str(f)!r}, 3); p.reset(); "
                "a = p.act(np.tile([0,0,1,0,0,0,0,0,0,0,0,0,3.8], (3,1)), np.tile([0,0,1.2], (3,1))); "
                "assert a.shape == (3, 4) and np.isfinite(a).all(); "
                "assert 'torch' not in sys.modules and 'cfsim' not in sys.modules; print('ok')")
        r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=120)
        assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]
