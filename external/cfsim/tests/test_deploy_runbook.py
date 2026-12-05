"""audit-deploy B1: every ``deploy.*`` command of the day-of runbook (docs/deploy.md §2) runs verbatim against the
simulated twin. The only changes: ``--uris URI...`` -> ``--sim --n <number of URIs>`` and, for ``deploy.fly``,
``--fast --quiet --out <tmp>`` (no keyboard kill switch with --fast, no real-time wait, no files in flights/)."""
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cflib")

from deploy import fly as fly_cli                   # noqa: E402
from deploy import preflight as preflight_cli       # noqa: E402
from deploy.runner import load_flight               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "deploy.md"


def runbook_commands():
    """(section, command) for every `.venv/bin/python -m deploy.*` line in the bash blocks of §2."""
    text = DOC.read_text()
    sec = text[text.index("## 2. Day-of runbook"):text.index("## 3. ")]
    out, section = [], None
    for part in re.split(r"(^### [^\n]*$)", sec, flags=re.M):
        if part.startswith("### "):
            section = part[4:].split()[0]
            continue
        for block in re.findall(r"```bash\n(.*?)```", part, flags=re.S):
            joined = re.sub(r"\\\n\s*", " ", block)
            for line in joined.splitlines():
                line = line.split("  #")[0].strip()
                if line.startswith(".venv/bin/python -m deploy."):
                    out.append((section, line))
    return out


def to_sim(cmd: str, out_dir) -> tuple:
    """-> (module, argv) with --uris replaced by --sim --n k."""
    toks = shlex.split(cmd)
    assert toks[:2] == [".venv/bin/python", "-m"], cmd
    mod, args = toks[2], toks[3:]
    if "--uris" in args:
        i = args.index("--uris")
        j = i + 1
        while j < len(args) and not args[j].startswith("--"):
            j += 1
        uris = args[i + 1:j]
        assert uris and all(u.startswith("radio://") for u in uris), cmd
        args = args[:i] + ["--sim", "--n", str(len(uris))] + args[j:]
    if mod == "deploy.fly":
        args += ["--fast", "--quiet", "--out", str(out_dir)]
    return mod, args


def test_runbook_has_the_day1_commands():
    cmds = runbook_commands()
    secs = [s for s, _ in cmds]
    assert "2.5" in secs and "2.6" in secs and secs.count("2.7") == 4 and secs.count("2.8") == 2, cmds
    for _, c in cmds:
        assert "<" not in c and "..." not in c, f"placeholder in a runbook command: {c}"
        if "deploy.fly" in c:
            assert "--room" in c and "--takeoff-xy" in c and "--margin 0.5" in c, c


CMDS = runbook_commands()


@pytest.mark.parametrize("section,cmd", CMDS, ids=[f"{s}-{k}" for k, (s, _) in enumerate(CMDS)])
def test_runbook_command_runs_in_sim(section, cmd, tmp_path, capsys):
    mod, argv = to_sim(cmd, tmp_path)
    if mod == "deploy.preflight":
        assert preflight_cli.main(argv) == 0
        assert "PREFLIGHT PASSED" in capsys.readouterr().out
        return
    assert mod == "deploy.fly"
    rc = fly_cli.main(argv)
    out = capsys.readouterr()
    assert "REFUSING" not in out.err, out.err
    assert rc == 0, out.out + out.err
    d = sorted(Path(tmp_path).iterdir())[-1]
    if "--dry-run" in argv:
        assert "ALL CHECKS PASSED" in out.out
        assert re.search(r"x=[+-]\d\.\d{3} y=[+-]\d\.\d{3} z=.* roll=.* pitch=.* yaw=", out.out)
        return
    a, m = load_flight(d)
    assert m["ok"] and all(p == "landed" for p in m["final_phase"]), m["events"]
    assert m["policy_metadata"]["decision"] == "ok"
    assert (a["phase"] == 2).any()


def test_runbook_fly_command_works_as_a_subprocess(tmp_path):
    """The CLI entry point itself (python -m deploy.fly ...), first hardware flight command of §2.7."""
    cmd = next(c for s, c in CMDS if s == "2.7")
    mod, argv = to_sim(cmd, tmp_path)
    r = subprocess.run([sys.executable, "-m", mod, *argv], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "flight OK" in r.stdout


def test_old_runbook_margin_is_refused_with_a_clear_message(tmp_path, capsys):
    """B1 regression: the default 1.5 m margin in a 4 x 4 m room leaves the takeoff points outside their own
    fence; fly must refuse BEFORE connecting and name the margin."""
    rc = fly_cli.main(["--sim", "--n", "2", "--takeoff-xy", "0", "-0.6", "0", "0.6", "--room", "-2", "2", "-2", "2",
                       "2.5", "--policy", "expert", "--targets", "hover", "--height", "0.3", "--fast", "--quiet",
                       "--out", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 2 and "REFUSING TO FLY" in err and "--margin" in err and "takeoff point" in err
    d = sorted(Path(tmp_path).iterdir())[-1]
    _, m = load_flight(d)
    assert m["aborted"] and m["links"] and not any(l["sent"]["setpoint"] for l in m["links"])


def test_margin_geometry_numbers():
    from deploy.safety import RoomConfig, takeoff_clearance
    xy = np.array([[0, -0.6], [0, 0.6]])
    lo, hi = RoomConfig(x=(-2, 2), y=(-2, 2), height=2.5, margin_xy=0.5).fence_for(xy)
    assert np.allclose(takeoff_clearance(lo, hi), [0.9, 0.9])
    lo, hi = RoomConfig(x=(-2, 2), y=(-2, 2), height=2.5, margin_xy=1.5).fence_for(xy)
    assert np.allclose(takeoff_clearance(lo, hi), [-0.1, -0.1])          # each takeoff point outside its fence


def runbook_calib_commands():
    """`.venv/bin/python -m calib.*` lines in §2 (the pre-student expert check, audit-ml m6)."""
    text = DOC.read_text()
    sec = text[text.index("## 2. Day-of runbook"):text.index("## 3. ")]
    out = []
    for block in re.findall(r"```bash\n(.*?)```", sec, flags=re.S):
        for line in re.sub(r"\\\n\s*", " ", block).splitlines():
            line = line.split("  #")[0].strip()
            if line.startswith(".venv/bin/python -m calib."):
                out.append(line)
    return out


def test_runbook_expert_check_runs_in_sim(tmp_path):
    """C4 then `calib.fit --check-expert`, as written, with --uris -> --sim --fast and the printed flight dir.
    Exit 0 (expert fine) and 3 (WARNING) both mean the check ran; seed 0's randomised twin is a heavy drone (+13 %
    hover thrust), so 3 is expected there. 2 = no hover measured = broken."""
    cmds = runbook_calib_commands()
    assert [shlex.split(c)[2] for c in cmds] == ["calib.run", "calib.fit"], cmds
    mod, argv = to_sim(cmds[0], tmp_path)
    argv += ["--fast", "--quiet", "--no-keyboard", "--out", str(tmp_path)]
    r = subprocess.run([sys.executable, "-m", mod, *argv], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    d = [p for p in Path(tmp_path).iterdir() if p.is_dir()]
    assert len(d) == 1
    toks = shlex.split(cmds[1])
    toks = [str(d[0]) if t.startswith("flights/") else t for t in toks]
    r = subprocess.run([sys.executable, *toks[1:], "--no-replay"], cwd=ROOT, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode in (0, 3), r.stdout + r.stderr
    assert "expert check" in r.stdout
