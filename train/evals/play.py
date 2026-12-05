"""Run paired, one-episode lanes with frozen opponents and counter-based starts."""

from collections import defaultdict
from dataclasses import dataclass

import torch

from policy.api import observe
from train.league.common import SIDES, episode_columns


@dataclass
class Player:
    model: object
    random: bool = False
    pilot: object = None


@torch.no_grad()
def play(env, matches, episodes):
    """Each matchup gets the same episode IDs and fixed number of lanes."""
    if len(matches) * episodes != env.n:
        raise ValueError("matchup lane count differs from the environment")
    grouped = [{}, {}]
    for side in range(len(SIDES)):
        groups = defaultdict(list)
        players = {}
        for i, pair in enumerate(matches):
            player = pair[side]
            identity = id(player)
            players[identity] = player
            groups[identity].append(torch.arange(i * episodes, (i + 1) * episodes, device=env.device))
        for identity, slices in groups.items():
            player = players[identity]
            if player.random and len(slices) > 1:
                # Use identical random draws in paired matchups regardless of the other brain.
                for i, rows in enumerate(slices):
                    grouped[side][identity, i] = (player, rows)
            else:
                grouped[side][identity, 0] = (player, torch.cat(slices))

    views = env.reset()
    memories = [{}, {}]
    random_draws = [{}, {}]
    for i, groups in enumerate(grouped):
        for key, (player, _) in groups.items():
            if player.random:
                random_draws[i][key] = torch.Generator(device=env.device).manual_seed(env.seed + i)

    maximum_steps = (env.timeout_tick + env.cfg.clock.ticks_per_step - 1) // env.cfg.clock.ticks_per_step
    # One completion poll per simulated second, using the simulator clock.
    poll = env.cfg.clock.hz // env.cfg.clock.ticks_per_step
    results = None
    for step in range(maximum_steps):
        goals = []
        for i, side in enumerate(SIDES):
            tokens = observe(views, side)
            goal = tokens.position.new_empty((env.n, 6))
            for key, (player, indices) in grouped[i].items():
                distribution, _, memory = player.model.act(tokens.select(indices), memories[i].get(key))
                memories[i][key] = memory
                action = distribution.mode()
                if player.random:
                    action = torch.randn(action.shape, device=env.device, generator=random_draws[i][key])
                goal.index_copy_(0, indices, distribution.goal(action))
            goals.append(goal)
        views, _, done, info = env.step(*goals, shaping_scale=0.0)
        columns = episode_columns(env, info)
        if results is None:
            results = torch.zeros_like(columns)
        finished = done & (results[:, -2] == 0)
        results = torch.where(finished[:, None], columns, results)
        if (step + 1) % poll == 0 and done.all():
            break
    return results.split(episodes)
