"""Joint likelihood for the ten residual pilot draws and a state-value critic."""

from dataclasses import replace

import torch
from torch import nn

from fixedwing.api import LQRPilot, ResidualConfig, ResidualPilot


class PilotPolicy(nn.Module):
    def __init__(self, pilot, critic_width):
        super().__init__()
        self.pilot = pilot
        self.critic = nn.Sequential(
            nn.Linear(pilot.feature_size + 1, critic_width), nn.Tanh(),
            nn.Linear(critic_width, critic_width), nn.Tanh(), nn.Linear(critic_width, 1),
        )
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)

    def sample(self, observation, state=None):
        delta, log_prob = self.pilot.sample(observation)
        return delta, log_prob, state

    def log_prob(self, observations, actions, initial_state, episode_starts):
        terms = self.pilot.log_prob(observations["features"], actions)
        return torch.where(observations["live"], terms, 0.0).sum(dim=-1)

    def entropy(self, observations, initial_state, episode_starts):
        return self.pilot.entropy() * observations["live"].sum(dim=-1)

    def critic_observation(self, slots, wing, goal, time_left):
        # The value sees actual actuator state and time remaining at the start
        # of the brain interval. No pilot state needs to advance to compute it.
        features = self.pilot.features(slots, wing, goal, wing.controls)
        return torch.cat((features, time_left[..., None]), dim=-1)

    def value(self, observations, initial_state=None, episode_starts=None):
        return self.critic(observations["critic"]).squeeze(-1)

    @torch.no_grad()
    def rescale_value_output(self, scale, shift):
        output = self.critic[-1]
        output.weight.mul_(scale)
        output.bias.mul_(scale).add_(shift)

    @torch.no_grad()
    def widen(self, fraction):
        """Re-express the learned offsets and exploration in the wider travel units."""
        pilot = self.pilot
        old = pilot.cfg.authority_fraction
        if old:
            scale = old / fraction
            output = pilot.net[-1]
            output.weight.mul_(scale)
            output.bias.mul_(scale)
            pilot.log_std.add_(output.bias.new_tensor(scale).log())
        pilot.cfg = replace(pilot.cfg, authority_fraction=fraction)


def load_pilot(path, cfg, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    pilot = ResidualPilot(
        LQRPilot(cfg.pilot, max_load=cfg.rules.max_load),
        cfg=ResidualConfig(**checkpoint["residual_config"]),
    ).to(device)
    pilot.load_state_dict(checkpoint["pilot"])
    return pilot.eval()
