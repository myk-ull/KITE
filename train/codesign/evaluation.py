"""League-equivalent, paired, one-episode lanes for airframe scoring."""

from copy import copy
from dataclasses import replace
from math import ceil, isfinite
from time import perf_counter

import torch

from aerodeck.runtime import DeckBuilder
from aerodeck.runtime.envelope import STALL_MARGIN
from aerodeck.runtime.trust import LAYOUT_FAMILIES
from contracts.api import messages as msg
from fixedwing.api import DEFAULT_CHECKPOINT, DEFAULT_TRUST, GATE_NAMES, DeckPool
from policy.api import observe
from sim.env import load_terrain
from sim.world.atmosphere import isa_rho
from train.league.common import SIDES, make_env, map_config
from train.pilot.site import MAPS, PilotPool

RATES = ("reach", "quad_hit", "crash", "timeout", "quad_crash")


class MPSPilotPool(PilotPool):
    def _slot_rows(self, deck, raw, keep):
        rows = DeckPool._slot_rows(self, deck, raw, keep)
        # Mirror fixedwing.pilot.guidance_rates. MPS has no linalg.eig and
        # cannot store its fp64/complex128 inputs or outputs.
        closed = deck.A[keep] - deck.B[keep] @ deck.K[keep]
        poles, right = torch.linalg.eig(closed.cpu().double())
        poles = poles.to(dtype=torch.complex64, device=closed.device)
        right = right.to(dtype=torch.complex64, device=closed.device)
        # MPS supports complex solve_ex, but not complex inv_ex.
        eye = torch.eye(right.shape[-1], dtype=right.dtype, device=right.device).expand_as(right)
        left, info = torch.linalg.solve_ex(right, eye)
        channels = (right * left.transpose(-1, -2)).abs()[..., (6, 7, 0), :]
        decay = -poles.real
        rates = decay.gather(-1, channels.argmax(-1))
        slowest = decay.amin(-1, keepdim=True)
        usable = (info == 0) & torch.isfinite(channels).all((-1, -2))
        rows["guidance_rates"] = torch.where(usable[..., None], rates, slowest).clamp_min(0)
        return rows


def gate_counts(flags):
    return {
        "submitted": len(flags),
        "passed": int(flags.all(-1).sum()),
        "flags_passed": dict(zip(GATE_NAMES, flags.sum(0).tolist(), strict=True)),
    }


def fork_pool(pool):
    """Share immutable baseline tables and the builder across generations."""
    fork = copy(pool)
    fork.rows = pool.rows.copy()
    fork.hashes = pool.hashes.copy()
    fork.deck_source = pool.deck_source.copy()
    # Registration caches rejects as well as successful decks.
    fork._registered = pool._registered.copy()
    fork._counts = pool.gate_totals
    return fork


def outcome_summary(rates):
    values = dict(zip(RATES, rates.tolist(), strict=True))
    return {"fitness": values["reach"] - values["crash"], **values}


@torch.no_grad()
def play(env, rows, brains, games):
    views = env.reset(designs=rows.repeat_interleave(games))
    memory = [None] * len(brains)
    own_crashes = torch.zeros(env.n, dtype=torch.bool, device=env.device)
    maximum_steps = ceil(env.timeout_tick / env.cfg.clock.ticks_per_step)
    poll = env.cfg.clock.hz // env.cfg.clock.ticks_per_step
    for step in range(maximum_steps):
        goals = []
        for i, (side, brain) in enumerate(zip(SIDES, brains, strict=True)):
            distribution, _, memory[i] = brain.act(observe(views, side), memory[i])
            goals.append(distribution.goal(distribution.mode()))
        views, _, done, info = env.step(*goals, shaping_scale=0.0)
        events = info["events"]
        own_crashes |= events[
            :, [msg.EV_FW_GROUND, msg.EV_FW_STRUCTURAL, msg.EV_FW_MODEL_EXIT, msg.EV_FW_BAND, msg.EV_TRIPWIRE]
        ].any(-1)
        # The shared nonfinite event can also come from the quad. The truth
        # outcome plus the fixed-wing flight state resolve ownership.
        own_crashes |= env.fw.state.nonfinite
        if (step + 1) % poll == 0 and bool(done.all()):
            break
    if not bool(done.all()):
        raise RuntimeError("a lane did not finish within the configured GameEnv timeout")
    outcome = info["outcome"]
    own_crashes |= (outcome == msg.CRASH_FW) | (outcome == msg.CRASH_BOTH)
    indicators = torch.stack(
        (
            outcome == msg.REACHED,
            outcome == msg.TAGGED,
            own_crashes,
            outcome == msg.TIMEOUT,
            (outcome == msg.CRASH_QUAD) | (outcome == msg.CRASH_BOTH),
        ),
        dim=-1,
    )
    rates = indicators.reshape(len(rows), games, len(RATES)).float().mean(1)
    load = info["episode_stats"]["max_n"].reshape(len(rows), games).amax(-1)
    return rates, load


class Evaluator:
    def __init__(self, config, device, baseline, brains, games, seed):
        self.device, self.brains, self.games, self.seed = device, brains, games, seed
        self.maps = {}
        builder = DeckBuilder(DEFAULT_CHECKPOINT, device=device, trust_region=DEFAULT_TRUST)
        pool_type = MPSPilotPool if builder.device.type == "mps" else PilotPool
        for name in MAPS:
            cfg = map_config(name, config)
            terrain = load_terrain(cfg, device)
            pool = pool_type(
                builder,
                dt=cfg.clock.dt,
                rho=isa_rho(terrain.datum_m),
                cfg=replace(cfg.pool, allow_surrogate_decks=True),
            )
            rows, flags = pool.register(baseline)
            self.maps[name] = cfg, terrain, pool, rows, flags
        passed = torch.stack([entry[-1].all(-1) for entry in self.maps.values()]).all(0)
        if not bool(passed.any()):
            raise ValueError("no baseline designs pass the surrogate gates on both maps")
        self.baseline_gate = {
            "passed_both": int(passed.sum()),
            "by_map": {name: gate_counts(entry[-1]) for name, entry in self.maps.items()},
        }
        self.baseline = baseline[passed]
        for _, _, pool, rows, _ in self.maps.values():
            pool.set_bank(rows[passed])
        self.trust = builder.trust_region

    def evaluate(self, challengers):
        started = perf_counter()
        screening = {}
        for name, (cfg, terrain, baseline_pool, _, _) in self.maps.items():
            pool = fork_pool(baseline_pool)
            rows, flags = pool.register(challengers)
            screening[name] = cfg, terrain, pool, rows, flags
        passed = torch.stack([entry[-1].all(-1) for entry in screening.values()]).all(0)
        gates = {
            "passed_both": int(passed.sum()),
            "by_map": {name: gate_counts(entry[-1]) for name, entry in screening.items()},
            "seconds": perf_counter() - started,
        }
        rates_by_map, details, map_timings = {}, {}, {}
        for name, (cfg, terrain, pool, rows, _) in screening.items():
            started = perf_counter()
            rows = torch.cat((pool.bank, rows[passed]))
            ids = torch.arange(self.games, device=self.device).repeat(len(rows))
            env = make_env(
                name, pool, cfg, len(ids), self.device, self.seed, terrain=terrain, auto_reset=False, env_indices=ids
            )
            try:
                rates, loads = play(env, rows, self.brains, self.games)
                rates_by_map[name] = rates
                details[name] = self.details(pool, rows, loads)
            finally:
                env.close()
            map_timings[name] = {
                "seconds": perf_counter() - started,
                "lanes": len(ids),
                "timeout_tick": env.timeout_tick,
            }
        return passed, rates_by_map, details, gates, map_timings

    @staticmethod
    def details(pool, rows, loads):
        area, span = pool.rows["refs"][rows, :2].unbind(-1)
        cols = torch.stack(
            (
                span,
                area,
                span.square() / area,
                pool.rows["mass"][rows],
                pool.rows["operational_speed_min"][rows] / STALL_MARGIN,
                pool.rows["operational_speed_max"][rows],
                loads,
            ),
            dim=-1,
        ).tolist()
        fields = ("span_m", "area_m2", "aspect_ratio", "mass_kg", "v_s_m_s", "v_omax_m_s", "max_load_g")
        return [
            dict(
                zip(fields, (value if isfinite(value) else None for value in values), strict=True),
                layout=LAYOUT_FAMILIES[family],
                hash=pool.hashes[row],
            )
            for values, family, row in zip(cols, pool.rows["layout"][rows].tolist(), rows.tolist(), strict=True)
        ]
