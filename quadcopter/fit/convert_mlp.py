"""Convert a cfsim student NPZ to a self-contained Torch policy checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from runtime.mlp import MLPPolicy
from runtime.obs import OBS_VERSIONS


def convert(npz: Path, out: Path) -> None:
    source = npz.read_bytes()
    with np.load(io.BytesIO(source), allow_pickle=False) as archive:
        params = {name: archive[name] for name in archive.files}
    policy = MLPPolicy(params, n=1)
    checkpoint = {
        "source": npz.as_posix(),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "created_by": "python -m quadcopter.fit.convert_mlp",
        "weights_hash": policy.weights_hash,
        "obs_spec_version": policy.obs_version,
        "obs_dim": int(params["obs_dim"]),
        "features": params.get("features", np.asarray(OBS_VERSIONS[policy.obs_version])).tolist(),
        "activation": policy.activation,
        "obs_mean": torch.from_numpy(policy.obs_mean),
        "obs_std": torch.from_numpy(policy.obs_std),
        "act_scale": torch.from_numpy(policy.act_scale),
        "act_offset": torch.from_numpy(policy.act_offset),
        "out_margin": policy.out_margin,
        "metadata": policy.metadata,
        "meta": policy.meta,
    }
    for i, (weight, bias) in enumerate(zip(policy.W, policy.b)):
        checkpoint[f"W{i}"] = torch.from_numpy(weight)
        checkpoint[f"b{i}"] = torch.from_numpy(bias)
    if policy.shadow is not None:
        expert = policy.shadow
        # runtime/expert.py resolves the metadata against its defaults and firmware.
        # Its position/velocity limits mirror position_controller_pid.c (2026.08).
        checkpoint["expert"] = {
            "gains": expert.g,
            "firmware": expert.firmware,
            "dt": expert.dt,
            "rpyt_limits": (expert.min_thrust, expert.max_thrust),
            "pos_limit": torch.from_numpy(expert.lim_pos),
            "vel_limit": torch.from_numpy(expert.lim_vel),
            "filter_coeffs": expert.pid_pos.c,
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out)
    print(f"{out} | obs v{policy.obs_version} | {policy.task}")
    print(f"  source sha256:  {checkpoint['source_sha256']}")
    print(f"  weights sha256: {policy.weights_hash}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    convert(args.npz, args.out)


if __name__ == "__main__":
    main()
