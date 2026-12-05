"""Use the league's LQR bank and a stationary quad for isolated flights."""

from dataclasses import replace

import torch

from fixedwing.api import DEFAULT_BANK, DEFAULT_CHECKPOINT, SEA_LEVEL_BANK, SITE_RHO
from quadcopter.api import FittedQuad, QuadConfig, StubQuad
from sim.api import GameEnv
from train.league.common import map_config
from train.pilot.site import PilotPool


class ParkedQuad(StubQuad):
    """Keep the legal reset pose, regardless of Goals or estimate offsets."""

    version = "sanity-parked-1"

    def step(self, target, active=None):
        return self.out


class UnopposedEnv(GameEnv):
    def _views(self):
        views = super()._views()
        track = views["fixedwing"]["other"].clone()
        track[:, :3] = views["fixedwing"]["self"][:, :3]
        track[:, 3:] = 0
        views["fixedwing"]["other"] = track
        return views


def load_pool(name, device, checkpoint=DEFAULT_CHECKPOINT):
    flat = name == "flat"
    return PilotPool.load(
        device, checkpoint=checkpoint, bank=SEA_LEVEL_BANK if flat else DEFAULT_BANK,
        rho=1.225 if flat else SITE_RHO,  # ISA sea level / site density, plan-sim §9.1.
    )


def make_env(name, pool, n, seed, *, opposed=False, config=None, **kwargs):
    cfg = map_config(name, config)
    if opposed:
        quad = FittedQuad(QuadConfig(), n, pool.device)
        cls = GameEnv
    else:
        cfg = replace(cfg, rules=replace(cfg.rules, terminate_tagged=False))
        quad = ParkedQuad(cfg.quad, n, pool.device)
        cls = UnopposedEnv
    env = cls(cfg, n, pool.device, seed, pool=pool, quad=quad, **kwargs)
    if env.terrain.name != name:
        env.close()
        raise ValueError(f"expected {name} terrain, found {env.terrain.name}")
    return env


def parked_goal(views):
    track = views["quad"]["self"]
    return torch.cat((track[:, :3], torch.zeros_like(track[:, 3:6])), -1)


def max_steps(env):
    return -(-env.timeout_tick // env.cfg.clock.ticks_per_step)
