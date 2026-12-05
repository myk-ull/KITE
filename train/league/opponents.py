"""Permanent teacher and BC anchors plus PFSP over frozen historical snapshots."""

from copy import deepcopy
from dataclasses import dataclass

import torch


@dataclass
class Opponent:
    name: str
    brain: object
    pilot: object = None
    games: int = 0
    wins: int = 0

    @property
    def weight(self):
        # Beta(1, 1) gives unseen opponents equal sampling weight.
        return (self.wins + 1) / (self.games + 2)


def freeze(model):
    return deepcopy(model).requires_grad_(False).eval()


class Opponents:
    def __init__(self, teacher, bc, seed):
        self.pool = [Opponent("teacher", teacher), Opponent("bc", freeze(bc))]
        self.rng = torch.Generator(device="cpu").manual_seed(seed)

    def snapshot(self, name, brain, pilot=None):
        self.pool.append(Opponent(name, freeze(brain), freeze(pilot) if pilot is not None else None))

    def assign(self, lanes, group_count, device):
        groups = min(group_count, lanes)
        weights = torch.tensor([opponent.weight for opponent in self.pool], dtype=torch.float64)
        draws = torch.multinomial(weights, groups, replacement=True, generator=self.rng).sort().values
        draws, counts = draws.unique_consecutive(return_counts=True)
        partitions = torch.arange(lanes, device=device).tensor_split(groups)
        offset = 0
        assignments = []
        for index, count in zip(draws.tolist(), counts.tolist(), strict=True):
            assignments.append((self.pool[index], torch.cat(partitions[offset:offset + count])))
            offset += count
        return assignments
