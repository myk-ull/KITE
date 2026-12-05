"""Counter-based, lane-local SplitMix64 in signed int64 PyTorch."""

import math

import torch

# SplitMix64 constants, represented as signed int64 for PyTorch.
_GOLDEN = -7046029254386353131
_MIX1 = -4658895280553007687
_MIX2 = -7723592293110705685


def _logical_shift(x, k):
    return (x >> k) & ((1 << (64 - k)) - 1)


def _mix(x):
    x = (x ^ _logical_shift(x, 30)) * _MIX1
    x = (x ^ _logical_shift(x, 27)) * _MIX2
    return x ^ _logical_shift(x, 31)


class EpisodeRNG:
    def __init__(self, seed: int, env: torch.Tensor, episode: torch.Tensor):
        signed_seed = (seed + 2**63) % 2**64 - 2**63
        seed_key = _mix(torch.full_like(env, signed_seed) + _GOLDEN)
        self.key = _mix(seed_key ^ _mix(env + _MIX1) ^ _mix(episode + _MIX2))
        self.offset = 0

    def uniform(self, count: int):
        draw = torch.arange(self.offset + 1, self.offset + count + 1, device=self.key.device, dtype=torch.int64)
        self.offset += count
        bits = _logical_shift(_mix(self.key[:, None] + _GOLDEN * draw), 40)
        # The high 24 bits give exactly representable float32 values in [0, 1).
        return bits.to(torch.float32) * (2**-24)

    def normal(self, count: int):
        # Box–Muller; avoid log(0) at the smallest representable uniform draw.
        u, v = self.uniform(2 * count).reshape(-1, 2, count).unbind(1)
        return (-2 * u.clamp_min(2**-24).log()).sqrt() * (math.tau * v).cos()
