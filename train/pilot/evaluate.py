"""Deterministic, held-out Phase A panel and league-compatible evaluation reports."""

import argparse
import json
from dataclasses import fields
from pathlib import Path
from time import perf_counter

import torch

from .courses import DEFAULT_LAP_S, EVENTS, KINDS, MARKER, WAYPOINT, Courses, physical_events
from .model import load_pilot
from .site import MAPS, load_pool, make_env

# Plan-train §1's panel places up to four designs in each layout.
DESIGNS_PER_LAYOUT = 4
# OPEN: no source. Fixed seeds for paired course geometry.
EVAL_SEEDS = (0, 1)


def split_banks(pools, designs_per_layout):
    """Hold out unique design hashes across both maps, including at different densities."""
    panel, held_out = {}, set()
    for terrain, pool in pools.items():
        families = {}
        for row in pool.bank.tolist():
            if pool.deck_source[row] != "truth":
                raise ValueError(f"{terrain} panel requires truth-confirmed designs")
            family = int(pool.rows["layout"][row].item())
            families.setdefault(family, []).append(row)
        candidates = []
        for rows in families.values():
            ordered = sorted(rows, key=lambda row: pool.hashes[row])
            candidates.extend(ordered[:min(designs_per_layout, max(1, len(rows) - 1))])
        panel[terrain] = candidates
        held_out.update(pool.hashes[row] for row in candidates)

    train = {}
    for terrain, pool in pools.items():
        train_rows = [row for row in pool.bank.tolist() if pool.hashes[row] not in held_out]
        if not train_rows or not panel[terrain]:
            raise ValueError(f"{terrain} needs distinct confirmed training and evaluation designs")
        train[terrain] = torch.tensor(train_rows, device=pool.device)
    return train, panel


def quantiles(values):
    values = values[values.isfinite()]
    if not values.numel():
        return [None, None]
    # Median and p95 per the existing fixedwing.eval_pilot report.
    return torch.quantile(values, values.new_tensor([0.50, 0.95])).tolist()


def _metrics(path, captured, events, counts, point):
    capture_times = captured[point]
    captures = int(capture_times.isfinite().sum())
    failures = int(events.any(-1).sum())
    reasons = dict(zip(EVENTS, events.sum(0).tolist(), strict=True))
    ticks, saturated = counts.sum(0).tolist()
    return {
        "flights": len(events),
        "physical_terminations": failures,
        "physical_termination_rate": failures / len(events),
        "events": reasons,
        "physical_rates_by_reason": {name: count / len(events) for name, count in reasons.items()},
        "waypoint_captures": captures,
        "waypoint_flights": len(capture_times),
        "capture_rate": captures / len(capture_times) if len(capture_times) else None,
        "waypoint_capture_s": quantiles(capture_times),
        "cross_track_m_p50_p95": quantiles(path),
        "saturation_rate": saturated / ticks,
        "tracking_samples": int(path.isfinite().sum()),
    }


class Panel:
    """Reuse identical decks, starts, deadlines and Goal streams for each pilot."""

    def __init__(self, terrain, pool, rows, device, lap_s, seeds, *, cuda_graph):
        self.hashes = [pool.hashes[row] for row in rows]
        self.seeds = list(seeds)
        replicate = len(KINDS) * len(seeds)
        self.env = make_env(terrain, len(rows) * replicate, device, seeds[0], pool=pool, auto_reset=False)
        self.base = self.env.pilot
        self.cuda_graph = cuda_graph
        n = self.env.n
        self.full = torch.ones(n, dtype=torch.bool, device=device)
        self.env.slots.assign(torch.tensor(rows, device=device).repeat(replicate), self.full)
        self.courses = Courses(self.env, lap_s)
        self.kind = torch.arange(len(KINDS)).repeat_interleave(len(rows)).repeat(len(seeds))
        draws = torch.cat([
            torch.rand((7, len(KINDS) * len(rows)), generator=torch.Generator().manual_seed(seed))
            for seed in seeds
        ], dim=1)
        self.start = self.courses.reset(self.full, kind=self.kind.to(device), draws=draws.to(device))
        self.sample_lanes = torch.arange(len(KINDS), device=device) * len(rows)
        self.age = torch.zeros(n, dtype=torch.long, device=device)
        self.events = torch.zeros((n, len(EVENTS)), dtype=torch.bool, device=device)
        self.captured = self.courses.speed.new_full((n,), torch.inf)
        self.counts = self.age.new_zeros((n, 2))
        self.steps = int(self.courses.deadline.amax().item()) // self.env.cfg.clock.ticks_per_step
        self.point = self.courses.point.cpu()

    def _restore(self, pilot):
        self.age.zero_()
        self.events.zero_()
        self.captured.fill_(torch.inf)
        self.counts.zero_()
        self.env.fw.reset(self.full, *self.start)
        pilot.reset(self.full)

    @torch.no_grad()
    def run(self, pilot):
        started = perf_counter()
        env, courses = self.env, self.courses
        clock, rules = env.cfg.clock, env.cfg.rules
        self._restore(pilot)
        flight = env.fw.state

        def advance():
            active = ~self.events.any(-1) & self.captured.isinf() & (self.age < courses.deadline)
            started_live = active
            goal = courses.goal(self.age)
            for _ in range(clock.ticks_per_step):
                command = pilot.act(env.slots, env.fw.state, goal)
                wing = env.fw.step(command, active)
                self.age.add_(active)
                self.counts.add_(torch.stack((active, active & wing.saturated), dim=-1))
                self.events.logical_or_(active[:, None] & physical_events(wing, rules))
                active = active & ~self.events.any(-1)
                capture = active & courses.captured(wing.pos, goal)
                self.captured.copy_(torch.where(capture, self.age * clock.dt, self.captured))
                active = active & ~capture
            for field in fields(flight):
                getattr(flight, field.name).copy_(getattr(env.fw.state, field.name))
            env.fw.state = flight
            path = courses.path_error(flight.pos)
            path = torch.where(started_live & path.isfinite(), path, torch.nan)
            return path, flight.pos.index_select(0, self.sample_lanes)

        graph = None
        if self.cuda_graph:
            stream = torch.cuda.Stream(device=env.device)
            stream.wait_stream(torch.cuda.current_stream(env.device))
            with torch.cuda.stream(stream):
                advance()
                self._restore(pilot)
                for field in fields(flight):
                    getattr(flight, field.name).copy_(getattr(env.fw.state, field.name))
                env.fw.state = flight
            torch.cuda.current_stream(env.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = advance()
            self._restore(pilot)
            for field in fields(flight):
                getattr(flight, field.name).copy_(getattr(env.fw.state, field.name))
            env.fw.state = flight

        history = self.courses.speed.new_empty((self.steps + 1, env.n))
        # The seeded start is a valid path measurement even if the first
        # physics tick terminates before producing a finite position.
        history[0] = courses.path_error(self.start[0])
        tracks = self.courses.speed.new_empty((self.steps + 1, len(KINDS), 3))
        tracks[0] = self.start[0].index_select(0, self.sample_lanes)
        for step in range(self.steps):
            if graph is None:
                outputs = advance()
            else:
                graph.replay()
            history[step + 1].copy_(outputs[0])
            tracks[step + 1].copy_(outputs[1])

        history, captured, events, counts = (v.cpu() for v in (history, self.captured, self.events, self.counts))
        scenarios = {}
        for kind, name in enumerate(KINDS):
            lanes = self.kind == kind
            scenarios[name] = _metrics(history[:, lanes], captured[lanes], events[lanes], counts[lanes],
                                       self.point[lanes])
        summary = {"combined": _metrics(history, captured, events, counts, self.point), "scenarios": scenarios}
        lengths = self.age.index_select(0, self.sample_lanes).cpu().tolist()
        tracks = tracks.nan_to_num(nan=0, posinf=0, neginf=0).cpu()
        goals = courses.origin.index_select(0, self.sample_lanes).cpu().tolist()
        traces = {
            name: {
                "position": tracks[:(lengths[i] + clock.ticks_per_step - 1) // clock.ticks_per_step + 1, i].tolist(),
                "target": goals[i] if i in (MARKER, WAYPOINT) else None,
                "duration_s": lengths[i] * clock.dt,
                "captured": bool(captured[i * len(self.hashes)].isfinite()),
                "events": [event for event, hit in zip(EVENTS, events[i * len(self.hashes)].tolist()) if hit],
            }
            for i, name in enumerate(KINDS)
        }
        record = {"pilot_sha256": pilot.hash, "flight_wall_s": perf_counter() - started, "overall": summary}
        return record, {"seed": self.seeds[0], "design_hash": self.hashes[0], "dt": clock.brain_dt, "courses": traces}

    def report(self, baseline, current, checkpoint):
        # The Phase B/C reader already consumes this field. It now carries
        # geometric path distance for the fixed, held-out evaluation flights.
        variants = {}
        for key, result in (("lqr", baseline), ("residual", current)):
            overall = result["overall"]
            combined = overall["combined"]
            variants[key] = {**result, "overall": {**overall, "combined": {
                **combined, "position_m_p50_p95": combined["cross_track_m_p50_p95"],
            }}}
        return {
            "terrain": self.env.terrain.name, "seeds": self.seeds, "design_hashes": self.hashes,
            "bank_sha256": self.env.pool.bank_hash, "lap_s": self.courses.lap_s,
            "checkpoint": str(checkpoint), "runs": variants,
        }


def score(results):
    """Equal weight for each map and scenario family in the fixed panel."""
    p95 = [row["cross_track_m_p50_p95"][1] for result in results.values()
           for row in result["overall"]["scenarios"].values()]
    return None if any(value is None for value in p95) else sum(p95) / len(p95)


def passes(results, baseline):
    for terrain, result in results.items():
        reference = baseline[terrain]["overall"]["combined"]
        combined = result["overall"]["combined"]
        if (combined["physical_terminations"] > reference["physical_terminations"]
                or combined["waypoint_captures"] < reference["waypoint_captures"]):
            return False
    value = score(results)
    return value is not None and value <= score(baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--terrain", choices=MAPS, required=True)
    parser.add_argument("--designs-per-layout", type=int, default=DESIGNS_PER_LAYOUT)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--lap-s", type=float)
    parser.add_argument("--threads", type=int, default=2, help="same CPU settings as sim.bench")
    parser.add_argument("--no-cuda-graph", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    pool = load_pool(args.terrain, args.device, bank=args.bank)
    snapshot = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    saved = snapshot.get("bank_info", {}).get(args.terrain, {})
    hashes = saved.get("eval_hashes")
    if hashes is None:
        _, selected = split_banks({args.terrain: pool}, args.designs_per_layout)
        rows = selected[args.terrain]
    else:
        index = {pool.hashes[row]: row for row in pool.bank.tolist()}
        rows = [index[design] for design in hashes]
    phase = snapshot.get("phase_config", {})
    seeds = args.seed or phase.get("eval_seeds", EVAL_SEEDS)
    lap_s = args.lap_s if args.lap_s is not None else phase.get("lap_s", DEFAULT_LAP_S)
    panel = Panel(args.terrain, pool, rows, args.device, lap_s, seeds,
                  cuda_graph=args.device == "cuda" and not args.no_cuda_graph)
    baseline, _ = panel.run(panel.base)
    current, _ = panel.run(load_pilot(args.checkpoint, panel.env.cfg, args.device))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(panel.report(baseline, current, args.checkpoint), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
