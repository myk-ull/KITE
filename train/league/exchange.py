"""Publish a point-in-time archive for pulling active training runs from Antioch."""

from pathlib import Path
import tarfile


def publish(root):
    root = Path(root)
    files = (
        "metrics.jsonl", "bc_validation.jsonl", "g3.json", "residual.json", "training_designs.json",
        "run_config.json", "training_done.json", "bc", "checkpoints",
    )
    archive = root / ".exchange.tar.gz.tmp"
    with tarfile.open(archive, mode="w:gz", compresslevel=1) as stream:
        for name in files:
            path = root / name
            if path.exists():
                stream.add(path, arcname=name)
    archive.replace(root / "exchange.tar.gz")
