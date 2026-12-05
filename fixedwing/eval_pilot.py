"""Compare the baseline and bandwidth-tuned LQR on batched fixed-wing flights."""

import argparse
import json
import math
from dataclasses import dataclass, fields, replace
from fnmatch import fnmatchcase
from pathlib import Path
from time import perf_counter

import torch

from aerodeck import schema
from aerodeck.runtime.deck import GRAVITY, RHO0
from aerodeck.runtime.trust import LAYOUT_FAMILIES, layout_ids
from aerodeck.surrogate.loss import ATTACHED_SLICE
from sim.api import GameEnv, SimConfig

from .api import (
    DEFAULT_BANK,
    DEFAULT_CHECKPOINT,
    DEFAULT_TRUST,
    SEA_LEVEL_BANK,
    SITE_RHO,
    DeckPool,
    LQRPilot,
    PoolConfig,
)
from .pilot import guidance_rates


class EvaluationPool(DeckPool):
    """Reuse the runtime gates with a reproducible, stratified evaluation sample."""

    def _register(self, raw, truth_tables=None, table_rows=None):
        if self.designs_per_layout is not None:
            families = layout_ids(raw)
            order = torch.randperm(len(raw), generator=torch.Generator().manual_seed(self.seed)).to(raw.device)
            chosen = torch.cat([
                order[families[order] == i][:self.designs_per_layout] for i in range(len(LAYOUT_FAMILIES))
            ])
            raw = raw[chosen]
            if truth_tables is not None:
                if table_rows is None:
                    table_rows = chosen.cpu()
                else:
                    table_rows = table_rows[chosen.cpu()]
        return super()._register(raw, truth_tables, table_rows)

    def _sample_bank(self):
        raise RuntimeError("the requested bank has no eligible decks with the requested source")

    def _slot_rows(self, deck, raw, keep):
        rows = super()._slot_rows(deck, raw, keep)
        if "guidance_rates" not in rows:
            rows["guidance_rates"] = guidance_rates(deck.A[keep], deck.B[keep], deck.K[keep])
        return rows


@dataclass(frozen=True)
class Scenario:
    name: str
    kind: str
    trim: int = 1
    bearing_deg: int = 0
    range_m: int = 0
    height_step: int = 0


# Task N supplies the waypoint grid and trim-range coverage.
SCENARIOS = (
    *(Scenario(f"level-{name}", "level", trim) for trim, name in enumerate(("low", "mid", "high"))),
    *(Scenario(f"waypoint-{bearing:03d}-{distance}m", "waypoint", bearing_deg=bearing, range_m=distance)
      for bearing in (0, 45, 90, 135, 180) for distance in (1000, 2000, 3000)),
    Scenario("climb-step", "level", height_step=1),
    Scenario("descend-step", "level", height_step=-1),
    Scenario("moving-straight", "line"),
    Scenario("moving-turn", "turn"),
    Scenario("moving-figure-8", "figure-8"),
    Scenario("marker", "marker"),
)

# plan-aerodeck §9.3, the nominal-reference flight window.
REFERENCE_S = 30
# OPEN: no source for moving-Goal curvature. Default to one lap over two
# nominal-reference windows. The figure-8 uses a second, opposite lap.
DEFAULT_LAP_S = 2 * REFERENCE_S
EVENT_NAMES = ("ground", "structural", "model_exit", "nonfinite")


class StallMargin:
    """Neutral-control, zero-sideslip attached CL peak, as in Tier 1."""

    def __init__(self, deck):
        alpha, beta, self.speed = deck._static_interp.axes
        self.alpha = alpha[ATTACHED_SLICE]
        static = deck._static.transpose(1, 2).unflatten(-1, schema.STATIC_SHAPE[1:])
        self.polar = static[:, 0, ATTACHED_SLICE, len(beta) // 2].transpose(1, 2).contiguous()
        self.design = torch.arange(len(self.polar), device=self.speed.device)

    def degrees(self, speed, alpha):
        lower = (torch.searchsorted(self.speed, speed, right=True) - 1).clamp(0, len(self.speed) - 2)
        low, high = self.speed[lower], self.speed[lower + 1]
        weight = ((speed - low) / (high - low)).clamp(0, 1)
        lift = torch.lerp(self.polar[self.design, lower], self.polar[self.design, lower + 1], weight[:, None])
        return (self.alpha[lift.argmax(-1)] - alpha).rad2deg()


class Courses:
    def __init__(self, env, scenarios, n_designs, lap_s):
        self.env = env
        self.scenarios = scenarios
        self.n_designs = n_designs
        self.lap_s = lap_s
        slots, cfg = env.slots, env.cfg
        device = env.device

        def lanes(values, dtype=None):
            return torch.tensor(values, device=device, dtype=dtype).repeat_interleave(n_designs)

        self.trim = lanes([scenario.trim for scenario in scenarios], torch.long)
        self.speed = slots.trim_speed.gather(1, self.trim[:, None]).squeeze(1)
        self.heading = torch.zeros_like(self.speed)  # All starts point north, ENU bearings are clockwise.
        self.marker = lanes([scenario.kind == "marker" for scenario in scenarios])
        self.waypoint = lanes([scenario.kind == "waypoint" for scenario in scenarios])
        self.point = self.marker | self.waypoint
        self.turn = lanes([scenario.kind in ("turn", "figure-8") for scenario in scenarios])
        self.eight = lanes([scenario.kind == "figure-8" for scenario in scenarios])
        self.start = self.speed.new_zeros((env.n, 3))
        # Clear the whole map for guidance-only scenarios. The marker approach
        # starts at the normal game AGL from the south edge of the start range.
        height = 0.0
        if math.isfinite(env.terrain.half_width_m):
            half_width = env.terrain.half_width_m
            grid = torch.arange(-half_width, half_width + env.terrain.cell_m, env.terrain.cell_m, device=device)
            knots = torch.cartesian_prod(grid, grid)
            height = env.terrain.height(knots).amax()
        self.start[:, 1] = torch.where(self.marker, -cfg.start.range_max_m, 0)
        self.start[:, 2] = torch.where(self.marker, env.terrain.height(self.start[:, :2]), height)
        self.start[:, 2] += cfg.start.height_agl_m
        step = lanes([scenario.height_step for scenario in scenarios], self.speed.dtype) * cfg.rules.tag_m
        # Offset moving-straight one tag radius cross-track to measure acquisition.
        offset = lanes([scenario.kind == "line" for scenario in scenarios]) * cfg.rules.tag_m
        self.origin = self.start.clone()
        self.origin[:, 0] += offset
        self.origin[:, 2] += step
        bearing = lanes([scenario.bearing_deg for scenario in scenarios], self.speed.dtype).deg2rad()
        distance = lanes([scenario.range_m for scenario in scenarios], self.speed.dtype)
        xy = distance[:, None] * torch.stack((bearing.sin(), bearing.cos()), -1)
        self.origin[:, :2] += xy
        self.origin[:, :2] = torch.where(self.marker[:, None], 0, self.origin[:, :2])
        # P2 only judges the horizontal reach. Use the game's starting AGL over
        # the marker itself as the altitude of the approach Goal.
        self.origin[:, 2] = torch.where(
            self.marker, env.terrain.height(self.origin[:, :2]) + cfg.start.height_agl_m, self.origin[:, 2]
        )

        # Per-design §8.4 time budget with one complete limit-load turn.
        low = slots.trim_speed[:, 0]
        radius = low.square() / (GRAVITY * math.sqrt(cfg.rules.max_load**2 - 1))
        point_time = (torch.where(self.marker, cfg.start.range_max_m, distance) + math.tau * radius) / low
        reference_time = torch.where(self.turn, torch.where(self.eight, 2 * lap_s, lap_s), REFERENCE_S)
        duration = torch.where(self.point, point_time, reference_time)
        self.brain_steps = (duration / cfg.clock.brain_dt).ceil().long()

    def goal(self, time):
        speed = self.speed
        turn_rate = math.tau / self.lap_s
        angle = turn_rate * (time % self.lap_s)
        turn_sign = torch.where(self.eight & (time >= self.lap_s), -1, 1)
        radius = speed / turn_rate
        east = torch.where(self.turn, turn_sign * radius * (1 - math.cos(angle)), 0.0)
        north = torch.where(self.turn, radius * math.sin(angle), speed * time)
        ve = torch.where(self.turn, turn_sign * speed * math.sin(angle), 0.0)
        vn = torch.where(self.turn, speed * math.cos(angle), speed)
        zero = torch.zeros_like(speed)
        position = self.origin + torch.where(
            self.point[:, None], 0, torch.stack((east, north, zero), -1)
        )
        velocity = torch.where(self.point[:, None], 0, torch.stack((ve, vn, zero), -1))
        return torch.cat((position, velocity), -1)


class FlightRun:
    def __init__(self, env, courses, pilot, *, cuda_graph):
        self.env, self.courses, self.pilot = env, courses, pilot
        self.body, self.cfg, self.slots = env.fw, env.cfg, env.slots
        active = torch.ones_like(courses.trim, dtype=torch.bool)
        self.rigid = self.body.reset(active, courses.start, courses.heading, courses.trim)
        self.pilot.reset(active)
        self.active = active
        self.events = active.new_zeros((len(active), len(EVENT_NAMES)))
        self.counter = courses.trim.new_zeros((len(active), 3))  # live, surface saturated, throttle saturated
        self.tick = courses.trim.new_zeros(())
        self.goal = courses.goal(0)
        self.capture = torch.where(self._in_radius(self.goal), 0., torch.full_like(courses.speed, torch.inf))
        self.deadline = courses.brain_steps * self.cfg.clock.ticks_per_step
        deck = self.slots.deck
        self.stall = StallMargin(deck)
        self.throttle_axis = deck._power_interp.axes[1]
        self.graph = None
        if cuda_graph:
            # Warm up on a side stream, then capture one brain step. Shape and
            # slot assignment are fixed for the paired flights in this batch.
            stream = torch.cuda.Stream(device=env.device)
            stream.wait_stream(torch.cuda.current_stream(env.device))
            with torch.cuda.stream(stream):
                self.advance()
            torch.cuda.current_stream(env.device).wait_stream(stream)
            self.restore()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.advance()
            self.restore()

    def restore(self):
        self.active.fill_(True)
        self.events.zero_()
        self.counter.zero_()
        self.tick.zero_()
        self._copy_flight(self.body.reset(
            self.active, self.courses.start, self.courses.heading, self.courses.trim
        ))
        self.capture.copy_(torch.where(self._in_radius(self.goal), 0., torch.inf))
        self.pilot.reset(self.active)

    def _copy_flight(self, latest):
        for field in fields(latest):
            getattr(self.rigid, field.name).copy_(getattr(latest, field.name))
        self.body.state = self.rigid

    def _in_radius(self, goal):
        delta = self.body.state.pos - goal[:, :3]
        distance = torch.where(self.courses.point, delta[:, :2].norm(dim=-1), delta.norm(dim=-1))
        return distance <= self.cfg.rules.reach_m

    def advance(self):
        for _ in range(self.cfg.clock.ticks_per_step):
            active = self.active & (self.tick < self.deadline)
            command = self.pilot.act(self.slots, self.body.state, self.goal)
            deck = self.slots.deck
            surface_sat = ((command[:, :-1].abs() >= deck.deflection_max) & deck.mask).any(-1)
            throttle_sat = (command[:, -1] <= self.throttle_axis[0]) | (command[:, -1] >= self.throttle_axis[-1])
            self.counter.add_(torch.stack((active, active & surface_sat, active & throttle_sat), -1))
            wing = self.body.step(command, active)
            self.tick.add_(1)
            structural = (wing.load < self.cfg.rules.min_load) | (wing.load > self.cfg.rules.max_load)
            model_exit = wing.exit_axes.any(-1) | (wing.off_map & ~wing.nonfinite)
            events = torch.stack((wing.ground, structural, model_exit, wing.nonfinite), -1)
            self.events.logical_or_(events & active[:, None])
            alive = active & ~events.any(-1)
            reached = self._in_radius(self.goal) & self.courses.point & alive
            first = reached & self.capture.isinf()
            self.capture.copy_(torch.where(first, self.tick * self.cfg.clock.dt, self.capture))
            self.active.copy_(alive & ~reached)
        self._copy_flight(self.body.state)

    def fly(self):
        dt = self.cfg.clock.brain_dt
        steps = self.courses.brain_steps.amax().item()
        history = self.courses.speed.new_full((steps, self.env.n, 3), torch.nan)
        started = perf_counter()
        for i in range(steps):
            live_at_start = self.active.clone()
            self.goal.copy_(self.courses.goal(i * dt))
            if self.graph is None:
                self.advance()
            else:
                self.graph.replay()
            time = (i + 1) * dt
            reference = self.courses.goal(time)
            wing = self.body.state
            position_error = (wing.pos - reference[:, :3]).norm(dim=-1)
            velocity_error = (wing.vel - reference[:, 3:]).norm(dim=-1)
            alpha_margin = self.stall.degrees(wing.speed, wing.alpha)
            valid = live_at_start & ~self.events.any(-1) & (i < self.courses.brain_steps)
            # The point-target sample can be at the substep where capture occurred.
            history[i] = torch.where(
                valid[:, None], torch.stack((position_error, velocity_error, alpha_margin), -1), torch.nan
            )
            first = valid & ~self.courses.point & (position_error <= self.cfg.rules.reach_m)
            self.capture.copy_(torch.where(first & self.capture.isinf(), time, self.capture))
        result = history.cpu(), self.capture.cpu(), self.events.cpu(), self.counter.cpu()
        return result, perf_counter() - started


def quantiles(values):
    values = values[torch.isfinite(values)]
    if not values.numel():
        return [None, None]
    return torch.quantile(values, values.new_tensor([0.50, 0.95])).tolist()


def summarize(result, family_ids, courses):
    history, capture, events, counter = result
    duration = courses.brain_steps.cpu() * courses.env.cfg.clock.brain_dt
    time = torch.arange(1, len(history) + 1) * courses.env.cfg.clock.brain_dt
    rules = courses.env.cfg.rules
    reports = []
    for s, scenario in enumerate(courses.scenarios):
        for i, family in enumerate(LAYOUT_FAMILIES):
            indices = (family_ids == i).nonzero().flatten() + s * courses.n_designs
            if not len(indices):
                continue
            pos, vel, margin = history[:, indices].unbind(-1)
            measured = pos.isfinite()
            late = measured & (time[:, None] > duration[indices] / 2)
            ticks, surfaces, throttle = counter[indices].sum(0).tolist()
            captures = capture[indices]
            # Per-second readout decimated from the 10 Hz tracking metrics.
            stride = courses.env.cfg.clock.hz // courses.env.cfg.clock.ticks_per_step
            trajectory = [
                {"s": round(time[t].item(), 3), "samples": int(measured[t].sum()),
                 "pos_m": quantiles(pos[t]), "vel_m_s": quantiles(vel[t])}
                for t in range(stride - 1, len(time), stride) if measured[t].any()
            ]
            terminal = events[indices]
            reports.append({
                "scenario": scenario.name,
                "layout": family,
                "n": len(indices),
                "position_m": quantiles(pos),
                "velocity_m_s": quantiles(vel),
                "capture_n": captures.isfinite().sum().item(),
                "capture_s": quantiles(captures),
                "events": dict(zip(EVENT_NAMES, terminal.sum(0).tolist(), strict=True)),
                "event_rates": dict(zip(EVENT_NAMES, terminal.float().mean(0).tolist(), strict=True)),
                "any_terminal_n": terminal.any(-1).sum().item(),
                "surface_saturation_fraction": surfaces / ticks if ticks else None,
                "throttle_saturation_fraction": throttle / ticks if ticks else None,
                "alpha_margin_p50_p05_deg": quantiles(-margin),
                "alpha_margin_min_deg": margin[margin.isfinite()].amin().item() if measured.any() else None,
                "tracking_fraction_within_reach": (pos[measured] <= rules.reach_m).float().mean().item()
                if measured.any() else None,
                "late_fraction_within_reach": (pos[late] <= rules.reach_m).float().mean().item()
                if late.any() else None,
                "tracking_fraction_within_tag": (pos[measured] <= rules.tag_m).float().mean().item()
                if measured.any() else None,
                "samples": int(measured.sum()),
                "trajectory": trajectory,
            })
            margins = reports[-1]["alpha_margin_p50_p05_deg"]
            reports[-1]["alpha_margin_p50_p05_deg"] = [-x if x is not None else None for x in margins]
    return reports


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--terrain", choices=("blue_mountains", "flat"), default="blue_mountains")
    # The Job M layout survey uses 50 sampled candidates per family.
    parser.add_argument("--designs-per-layout", type=int, default=50, help="candidates per layout, 0 selects all")
    parser.add_argument("--seed", type=int, default=0, help="layout-stratified sample seed")
    parser.add_argument("--source", choices=("both", "truth", "surrogate"), default="both")
    parser.add_argument("--truth-bank", type=Path)
    parser.add_argument("--surrogate-bank", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--trust-region", type=Path, default=DEFAULT_TRUST)
    parser.add_argument("--pilot", choices=("both", "baseline", "bandwidth"), default="both")
    parser.add_argument("--scenario", action="append", default=[], help="scenario glob, repeat to select a subset")
    parser.add_argument("--lap-s", type=float, default=DEFAULT_LAP_S, help="moving turn and figure-8 lap period")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--out", type=Path, help="write metadata, group summaries and time series as JSON")
    args = parser.parse_args()
    if args.designs_per_layout < 0:
        parser.error("--designs-per-layout must be nonnegative")
    if not math.isfinite(args.lap_s) or args.lap_s <= 0:
        parser.error("--lap-s must be positive and finite")
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    flat = args.terrain == "flat"
    cfg = SimConfig()
    if flat:
        cfg = replace(cfg, world=replace(cfg.world, flat_ground=True))
    truth = SEA_LEVEL_BANK if flat else DEFAULT_BANK
    banks = {
        "truth": args.truth_bank or truth,
        "surrogate": args.surrogate_bank or truth.with_name(truth.name.replace("_truth.pt", ".pt")),
    }
    scenarios = tuple(
        scenario for scenario in SCENARIOS
        if (scenario.kind != "marker" or not flat)
        and (not args.scenario or any(fnmatchcase(scenario.name, pattern) for pattern in args.scenario))
    )
    if not scenarios:
        raise SystemExit("no scenarios match the requested patterns and terrain")
    EvaluationPool.designs_per_layout = args.designs_per_layout or None
    EvaluationPool.seed = args.seed
    document = {"terrain": args.terrain, "device": args.device, "torch": torch.__version__,
                "seed": args.seed, "designs_per_layout": args.designs_per_layout, "lap_s": args.lap_s,
                "brain_hz": cfg.clock.hz // cfg.clock.ticks_per_step, "physics_hz": cfg.clock.hz,
                "reach_m": cfg.rules.reach_m, "tag_m": cfg.rules.tag_m, "runs": [], "skipped": {}}
    for source, bank in banks.items():
        if args.source not in ("both", source):
            continue
        print(f"Loading {source} bank {bank}", flush=True)
        try:
            pool = EvaluationPool.load(args.device, checkpoint=args.checkpoint, trust_region=args.trust_region,
                                       bank=bank.resolve(), rho=RHO0 if flat else SITE_RHO, dt=cfg.clock.dt,
                                       cfg=PoolConfig(allow_surrogate_decks=(source == "surrogate")))
            if any(row_source != source for row_source in pool.deck_source):
                raise ValueError(f"the bank does not contain exclusively {source} decks")
        except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
            document["skipped"][source] = str(exc)
            print(f"Unavailable {source} bank: {exc}", flush=True)
            continue
        bank_rows = pool.bank
        families = pool.rows["layout"][bank_rows].cpu()
        n = len(bank_rows)
        print(f"Gated {n} {source} designs in {len(scenarios)} scenarios", flush=True)
        env = GameEnv(cfg, n * len(scenarios), args.device, pool=pool, auto_reset=False)
        if not flat and env.terrain.name != args.terrain:
            raise SystemExit("Blue Mountains evaluation requires the stored terrain")
        rows = bank_rows.repeat(len(scenarios))
        env.slots.assign(rows, torch.ones_like(rows, dtype=torch.bool))
        courses = Courses(env, scenarios, n, args.lap_s)
        for variant in ("baseline", "bandwidth"):
            if args.pilot not in ("both", variant):
                continue
            print(f"Flying {source}/{variant}, {env.n} lanes", flush=True)
            pilot = LQRPilot(cfg.pilot, max_load=cfg.rules.max_load, baseline=variant == "baseline")
            run = FlightRun(env, courses, pilot, cuda_graph=args.device == "cuda" and not args.no_cuda_graph)
            result, wall = run.fly()
            summary = summarize(result, families, courses)
            document["runs"].append({
                "source": source, "pilot": variant, "bank": str(bank), "bank_sha256": pool.bank_hash,
                "pilot_version": pilot.version, "pilot_sha256": pilot.hash,
                "checkpoint_sha256": pool.checkpoint_hash, "trust_sha256": pool.trust_hash,
                "design_hashes": [pool.hashes[i] for i in bank_rows.tolist()],
                "scenarios": len(scenarios), "wall_s": wall, "groups": summary,
            })
            print(f"Finished {source}/{variant} in {wall:.1f} s, "
                  f"{int(result[2].any(-1).sum())}/{env.n} physical terminations", flush=True)
            for group in summary:
                print({key: value for key, value in group.items() if key != "trajectory"}, flush=True)
            del run, result
        env.close()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    if document["skipped"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
