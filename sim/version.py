"""Behaviour provenance for episode logs and league checkpoint compatibility."""

import json
import os
from hashlib import file_digest, sha256
from pathlib import Path

import torch

from contracts.api import CONTRACT_VERSION

from .config import SimConfig, config_dict

SIM_VERSION = "0.1.0-dev"
ROOT = Path(__file__).resolve().parents[1]


def stable_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _source_hash(*folders):
    digest = sha256()
    for folder in folders:
        for path in sorted((ROOT / folder).rglob("*.py")):
            relative = path.relative_to(ROOT)
            if any(
                part in ("tests", "tools", "bank", "fit", "validate", "dataset", "truth") for part in relative.parts
            ):
                continue
            digest.update(relative.as_posix().encode())
            with path.open("rb") as stream:
                digest.update(file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _catalogue_hash():
    directory = ROOT / "aerodeck/analytic"
    props = directory / "props.json"
    paths = [directory / "parts.json", props]
    paths.extend(ROOT / "refs/apc_perfiles_202602" / row["file"] for row in json.loads(props.read_text()))
    digest = sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        with path.open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def manifest(cfg=None, *, pool=None, pilot=None, quad=None, terrain=None, timeout_tick=None, compile_physics=False):
    config = config_dict(SimConfig() if cfg is None else cfg)
    entries = {
        "sim_version": SIM_VERSION,
        "contract_version": CONTRACT_VERSION,
        "config": config,
        "config_hash": stable_hash(config),
        "source_hash": _source_hash("sim", "contracts", "fixedwing", "quadcopter", "aerodeck"),
        "catalogue_sha256": _catalogue_hash(),
        "torch_version": str(torch.__version__),
        "triton_disabled": os.environ.get("AERODECK_NO_TRITON") == "1",
        "checkpoint_sha256": getattr(pool, "checkpoint_hash", None),
        "truth_tables_sha256": getattr(pool, "truth_hash", None),
        "trust_sha256": getattr(pool, "trust_hash", None),
        "bank_sha256": getattr(pool, "bank_hash", None),
        "deck_rho": getattr(pool, "effective_rho", None),
        "requested_deck_rho": getattr(pool, "rho", None),
        "pilot_version": getattr(pilot, "version", None),
        "pilot_sha256": getattr(pilot, "hash", None),
        "quad_version": getattr(quad, "version", None),
        "quad_sha256": getattr(quad, "hash", None),
        "terrain_id": getattr(terrain, "name", None),
        "terrain_sha256": getattr(terrain, "sha256", None),
        "terrain_datum_m": getattr(terrain, "datum_m", None),
        "timeout_tick": timeout_tick,
    }
    if compile_physics:
        entries["physics_backend"] = "torch.compile"
    return dict(entries, manifest_hash=stable_hash(entries))
