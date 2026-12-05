"""The policy brain and optional residual use one joint PPO likelihood."""

from dataclasses import replace

import torch
from torch import nn

from policy.api import Tokens
from train.ppo import PPO

TOKEN_FIELDS = ("tick", "static", "critic", "episode_start", "position", "heading", "speed_min", "speed_max")


def compact(tokens):
    return replace(tokens, view={})


def stack_tokens(tokens):
    first = tokens[0]
    return replace(first, **{
        name: torch.stack([getattr(row, name) for row in tokens])
        for name in TOKEN_FIELDS
        if torch.is_tensor(getattr(first, name))
    })


def token_step(tokens, step, start=None):
    return Tokens(
        tokens.side, tokens.tick[step], tokens.static[step], tokens.critic[step],
        tokens.episode_start[step] if start is None else start,
        tokens.position[step], tokens.heading[step],
        None if tokens.speed_min is None else tokens.speed_min[step],
        None if tokens.speed_max is None else tokens.speed_max[step],
        tokens.goal_dt_s, tokens.room, {},
    )


class LeaguePolicy(nn.Module):
    def __init__(self, brain, pilot=None):
        super().__init__()
        self.brain = brain
        self.pilot = pilot

    def score(self, obs, actions, memory):
        distribution, critic, memory = self.brain.act(obs["tokens"], memory)
        log_prob = distribution.log_prob(actions["goal"])
        entropy = distribution.entropy()
        if self.pilot is not None:
            terms = self.pilot.log_prob(obs["features"], actions["residual"])
            live = obs["live"]
            log_prob = log_prob + torch.where(live, terms, 0).sum(-1)
            entropy = entropy + self.pilot.entropy() * live.sum(-1)
        return log_prob, entropy, self.brain.value(critic), memory


class LeaguePPO(PPO):
    def _evaluate(self, obs, actions, state, starts):
        # The shared optimizer still handles minibatching, GAE and clipping.
        # Use a single recurrent forward pass for all three PPO terms.
        scores = []
        for step, start in enumerate(starts.unbind(0)):
            observation = {name: tensor[step] for name, tensor in obs.items() if name != "tokens"}
            observation["tokens"] = token_step(obs["tokens"], step, start)
            action = {name: tensor[step] for name, tensor in actions.items()}
            log_prob, entropy, value, state = self.policy.score(observation, action, state)
            scores.append((log_prob, entropy, value))
        return tuple(torch.stack(values) for values in zip(*scores, strict=True))
