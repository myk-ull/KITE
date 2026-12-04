"""Reproducible markdown headers for the A.5 milestone reports."""

from hashlib import sha256
from pathlib import Path
import shlex
import subprocess
import sys


REPORTS = Path(__file__).parent / "reports"


def source_identity():
    root = Path(__file__).resolve().parents[2]
    # Git is optional on aether: the supplied rsync intentionally excludes .git.
    proc = subprocess.run(("git", "rev-parse", "HEAD"), cwd=root, capture_output=True, text=True, check=False)
    commit = proc.stdout.strip() or None
    if not commit:
        # A runner can pass the originating commit explicitly.
        import os
        commit = os.getenv("AERODECK_GIT_COMMIT", "unavailable in this checkout")
    fields = ("schema.py", "grammar", "analytic", "truth", "dataset", "surrogate", "runtime", "validate")
    digest = sha256()
    package = root / "aerodeck"
    for name in fields:
        part = package / name
        paths = [part] if part.is_file() else sorted(part.glob("**/*.py"))
        for file in paths:
            digest.update(str(file.relative_to(package)).encode())
            digest.update(file.read_bytes())
    return dict(commit=commit, code_sha256=digest.hexdigest())


def report_header(title, module):
    provenance = source_identity()
    command = shlex.join((sys.executable, "-m", module, *sys.argv[1:]))
    return [f"# {title}", "", f"Base commit `{provenance['commit']}`", "",
            f"Python source SHA-256 `{provenance['code_sha256']}`", "", f"`{command}`", ""]


def write_report(path, lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)
    print(path, flush=True)
