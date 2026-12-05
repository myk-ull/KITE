"""Use the evaluator's bandwidth-tuned deck setup for both training maps."""

from dataclasses import replace

from fixedwing.api import DEFAULT_BANK, SEA_LEVEL_BANK, SITE_RHO
from fixedwing.eval_pilot import EvaluationPool
from sim.api import GameEnv, SimConfig


MAPS = ("blue_mountains", "flat")


class PilotPool(EvaluationPool):
    # Train on all gated designs. The paired evaluator subsamples after gates.
    designs_per_layout = None


def config_for_map(terrain):
    cfg = SimConfig()
    return replace(cfg, world=replace(cfg.world, flat_ground=terrain == "flat"))


def load_pool(terrain, device, *, bank=None, limit=None):
    flat = terrain == "flat"
    bank = bank or (SEA_LEVEL_BANK if flat else DEFAULT_BANK)
    if not bank.is_file():
        raise FileNotFoundError(bank)
    # ISA sea-level density and the Blue Mountains datum, plan-sim §9.1.
    return PilotPool.load(device, bank=bank.resolve(), rho=1.225 if flat else SITE_RHO, limit=limit)


def make_env(terrain, lanes, device, seed, **kwargs):
    env = GameEnv(config_for_map(terrain), lanes, device, seed, **kwargs)
    if env.terrain.name != terrain:
        raise ValueError(f"expected {terrain} terrain, found {env.terrain.name}")
    return env
