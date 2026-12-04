"""Sync code, start disjoint background ranges, and collect finished shards."""

from argparse import ArgumentParser
import os
import shlex
import subprocess

from .plan import REPO, SHARD_SIZE, Run, commit_hash, directory

HOST = "aether"  # User-provided generation host and directory.
REMOTE_ROOT = "~/cfsim-aerodeck"
REMOTE_PYTHON = "~/aerodeck-venv/bin/python"
LOCAL_PYTHON = REPO / ".venv" / "bin" / "python"
LOCAL_WORKERS = 14  # User-provided Mac worker allocation.
REMOTE_WORKERS = 32  # User-provided aether worker allocation.


def _transport():
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
    direct = ssh + ["-o", "ProxyCommand=none", "-o", "ControlMaster=no", "-o", "ControlPath=none"]
    # The configured aether LAN endpoint can remain reachable when its SSH
    # proxy is unavailable. Both modes use the same configured host identity.
    for command in (ssh, direct):
        test = subprocess.run([*command, HOST, "true"], capture_output=True, text=True)
        if test.returncode == 0:
            return command
    raise RuntimeError(test.stderr.strip() or f"could not reach {HOST}")


def _remote(ssh, command, *, capture=False):
    return subprocess.run([*ssh, HOST, command], check=True, text=True, capture_output=capture)


def _rsync(*args):
    subprocess.run(["rsync", *args], check=True)


def sync_code():
    ssh = _transport()
    _remote(ssh, f"mkdir -p {REMOTE_ROOT}")
    _rsync("-a", "--delete", "-e", shlex.join(ssh), "--exclude", ".venv", "--exclude", ".git",
           "--exclude", "data/", f"{REPO}/", f"{HOST}:{REMOTE_ROOT}/")
    return ssh


def _command(run_name, run, start, stop, workers):
    return ["-B", "-m", "aerodeck.dataset.generate", "--run", run_name, "--total", str(run.total),
            "--start", str(start), "--stop", str(stop), "--workers", str(workers),
            "--seed", str(run.seed), "--payload-mass", str(run.payload_mass), "--payload-x", str(run.payload_x)]


def start(run_name, run, local_count):
    folder = directory(run_name)
    run.ranges(0, local_count)
    run.ranges(local_count, run.total)
    ssh = sync_code()
    folder.mkdir(parents=True, exist_ok=True)
    commit = commit_hash()
    remote_folder = f"data/{shlex.quote(run_name)}"
    remote_args = shlex.join(_command(run_name, run, local_count, run.total, REMOTE_WORKERS))
    remote_pid = _remote(
        ssh, f"cd {REMOTE_ROOT} && mkdir -p {remote_folder} && "
        f"(nohup env AERODECK_GIT_COMMIT={shlex.quote(commit)} {REMOTE_PYTHON} {remote_args} "
        f">> {remote_folder}/aether.log 2>&1 </dev/null & echo $!)",
        capture=True,
    ).stdout.strip()
    env = os.environ | {"AERODECK_GIT_COMMIT": commit}
    local_args = _command(run_name, run, 0, local_count, LOCAL_WORKERS)
    with (folder / "local.log").open("ab") as log:
        local = subprocess.Popen(["nohup", str(LOCAL_PYTHON), *local_args], cwd=REPO, env=env,
                                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
    print(f"Mac [{0}, {local_count}) PID {local.pid}, {folder / 'local.log'}")
    print(f"aether [{local_count}, {run.total}) PID {remote_pid}, {REMOTE_ROOT}/{remote_folder}/aether.log")


def collect(run_name, *, to_aether=False):
    folder = directory(run_name)
    folder.mkdir(parents=True, exist_ok=True)
    # Keep transfer within the requested run and avoid racing either
    # machine's logs, manifest or regenerated index.
    ssh = _transport()
    arguments = ["-a", "-e", shlex.join(ssh), "--ignore-existing", "--include", "shard_*.npz",
                 "--include", "timing_*.json", "--include", "warm.json", "--include", "run.json", "--exclude", "*"]
    remote = f"{HOST}:{REMOTE_ROOT}/data/{run_name}/"
    local = f"{folder}/"
    if to_aether:
        _remote(ssh, f"mkdir -p {REMOTE_ROOT}/data/{shlex.quote(run_name)}")
        _rsync(*arguments, local, remote)
    else:
        _rsync(*arguments, remote, local)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("sync")
    launcher = sub.add_parser("start")
    launcher.add_argument("--run", required=True)
    launcher.add_argument("--total", required=True, type=int)
    launcher.add_argument("--local-count", required=True, type=int, help=f"Mac designs, multiple of {SHARD_SIZE}")
    launcher.add_argument("--seed", default=0, type=int)
    launcher.add_argument("--payload-mass", type=float, default=0.)
    launcher.add_argument("--payload-x", type=float, default=0.)
    collector = sub.add_parser("collect")
    collector.add_argument("--run", required=True)
    collector.add_argument("--to-aether", action="store_true")
    args = parser.parse_args()
    if args.action == "sync":
        sync_code()
    elif args.action == "collect":
        collect(args.run, to_aether=args.to_aether)
    else:
        start(args.run, Run(args.total, args.seed, args.payload_mass, args.payload_x), args.local_count)


if __name__ == "__main__":
    main()
