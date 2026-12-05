"""Save and load policy checkpoints with explicit simulator provenance."""

from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from contracts.api import CONTRACT_VERSION

from .brains import BrainConfig, GRUBrain, TransformerBrain
from .observe import feature_spec_hash

BRAIN_TYPES = {brain.kind: brain for brain in (GRUBrain, TransformerBrain)}


def save(path, brain, *, sim_version):
    """Save a brain and its schema. Pass SIM_VERSION from the simulation caller."""
    if not isinstance(sim_version, str) or not sim_version:
        raise ValueError("a simulator version is required")
    path = Path(path)
    state = {
        "weights": brain.state_dict(),
        "architecture": brain.kind,
        "side": brain.side,
        "config": asdict(brain.cfg),
        "feature_spec_hash": feature_spec_hash(brain.cfg.terrain_samples),
        "sim_version": sim_version,
        "contract_version": CONTRACT_VERSION,
    }
    with NamedTemporaryFile(prefix=f".{path.name}.", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load(path, *, device="cpu", sim_version=None):
    """Load an inference-ready brain, optionally checking the caller's SIM_VERSION."""
    state = torch.load(path, map_location=device, weights_only=True)
    cfg = BrainConfig(**state["config"])
    if state["feature_spec_hash"] != feature_spec_hash(cfg.terrain_samples):
        raise ValueError("checkpoint feature spec does not match this policy")
    if state["contract_version"] != CONTRACT_VERSION:
        raise ValueError("checkpoint contract version does not match this policy")
    if sim_version is not None and state["sim_version"] != sim_version:
        raise ValueError("checkpoint simulator version does not match the caller")
    brain = BRAIN_TYPES[state["architecture"]](state["side"], cfg).to(device)
    brain.load_state_dict(state["weights"])
    return brain.eval()
