"""Measure the isolated LQR's structural load response to guarded Goals."""

import argparse
import json
from dataclasses import dataclass
from math import pi
from pathlib import Path
from time import perf_counter

import torch

from aerodeck.runtime.deck import GRAVITY, RHO0, air_angles
from aerodeck.runtime.trim import trim

from .api import DEFAULT_BANK, LOAD_MAX, LOAD_MIN, SEA_LEVEL_BANK, SITE_RHO, DeckPool, DeckSlots, FixedWing, LQRPilot
from .body import start_rigid
from .goal_limiter import limit_goal
from .pilot import GOAL_HZ, guidance_rates


SITES = {"blue_mountains": (DEFAULT_BANK, SITE_RHO), "flat": (SEA_LEVEL_BANK, RHO0)}
SPEEDS = ("v_omin", "middle_trim", "upper_trim", "v_omax")
PROFILES = (
    ("level", 0, 0, False),
    ("pull_up_step", 1, 0, False),
    ("pull_up_ramp", 1, 0, True),
    ("pushover_step", -1, 0, False),
    ("pushover_ramp", -1, 0, True),
    ("turn_left_step", 0, 1, False),
    ("turn_right_ramp", 0, -1, True),
    ("descent_to_climb", -1, 0, False),
    ("banked_pull_up", 1, 1, False),
    ("banked_pushover", -1, -1, False),
)


@dataclass(frozen=True)
class SweepConfig:
    # OPEN: no source. Excitation and peak-observation windows, in 10 Hz intervals.
    ramp_intervals: int = 5
    recovery_intervals: int = 15
    # OPEN: no source. Offline memory and cache working-set size.
    designs_per_batch: int = 16


class SweepPool(DeckPool):
    def _slot_rows(self, deck, raw, keep):
        rows = super()._slot_rows(deck, raw, keep)
        rows["guidance_rates"] = guidance_rates(deck.A[keep], deck.B[keep], deck.K[keep])
        rows.update(self._endpoint(deck.subset(keep), rows))
        return rows

    def _endpoint(self, deck, rows):
        # The third production trim is inset from the thrust-limited endpoint.
        # Try the endpoint itself and retain solver status with its flight data.
        endpoint = trim(deck, rows["operational_speed_max"][:, None], self.rho)
        return dict(endpoint_state=endpoint.state[:, 0], endpoint_controls=endpoint.controls[:, 0],
                    endpoint_ok=endpoint.ok[:, 0])


class TrimmedEndpointPool(SweepPool):
    def _endpoint(self, deck, rows):
        low = rows["trim_speed"][:, -1]
        high = rows["operational_speed_max"]
        state = rows["trim_state"][:, -1]
        controls = rows["trim_controls"][:, -1]
        _, alpha, beta = air_angles(state[:, :3])
        limits = torch.where(deck.deflection_max > 0, deck.deflection_max, 1)
        # The endpoint is defined by thrust exhaustion. The initial command
        # coordinate expected by trim is delivered thrust as a fraction.
        seed = torch.cat((torch.stack((alpha, beta, state[:, 6]), -1), controls[:, :-1] / limits,
                          torch.ones_like(controls[:, -1:])), -1)
        # Reuse the continuation's plan-aerodeck §9.1 boundary refinement count.
        for _ in range(self.builder.envelope_config.boundary_refinements):
            speed = (low + high) / 2
            trial = trim(deck, speed[:, None], self.rho, initial=seed[:, None])
            accepted = trial.ok[:, 0]
            low = torch.where(accepted, speed, low)
            high = torch.where(accepted, high, speed)
            state = torch.where(accepted[:, None], trial.state[:, 0], state)
            controls = torch.where(accepted[:, None], trial.controls[:, 0], controls)
        return dict(endpoint_state=state, endpoint_controls=controls, endpoint_ok=torch.ones_like(low, dtype=torch.bool))


class ClearAir:
    """An unbounded level test volume at the bank's fixed density."""

    datum_m = 0.0

    @staticmethod
    def height(xy):
        return torch.zeros_like(xy[:, 0])

    @staticmethod
    def contains(xy):
        return torch.ones_like(xy[:, 0], dtype=torch.bool)


def reference_load(before, after, dt):
    """Signed kinematic normal load implied by the guarded velocity pair."""
    before_xy, after_xy = before[:, :2], after[:, :2]
    speed = (before.norm(dim=-1) + after.norm(dim=-1)) / 2
    a = torch.atan2(before[:, 2], before_xy.norm(dim=-1))
    b = torch.atan2(after[:, 2], after_xy.norm(dim=-1))
    cos_gamma = ((a + b) / 2).cos()
    az = cos_gamma + speed * (b - a) / (GRAVITY * dt)
    cross = before_xy[:, 0] * after_xy[:, 1] - before_xy[:, 1] * after_xy[:, 0]
    course = torch.atan2(cross, (before_xy * after_xy).sum(-1))
    ay = speed * cos_gamma * course / (GRAVITY * dt)
    return torch.hypot(az, ay).copysign(az)


@torch.no_grad()
def fly(pool, rows, fraction, config, speed_cases, profiles):
    n = len(rows)
    n_profiles, n_speeds = len(profiles), len(speed_cases)
    rows = rows.repeat(n_speeds * n_profiles)
    slots = DeckSlots(pool, len(rows), goal_load_fraction=fraction)
    active = torch.ones_like(rows, dtype=torch.bool)
    slots.assign(rows, active)
    def density(height):
        return torch.full_like(height, pool.rho)

    body = FixedWing(slots, pool.device, terrain=ClearAir(), density=density, dt=pool.dt)
    pilot = LQRPilot()
    pilot.reset(active)
    speed_index = torch.tensor(speed_cases, device=pool.device).repeat_interleave(n_profiles * n)
    endpoint = speed_index == len(SPEEDS) - 1
    index = torch.arange(len(rows), device=pool.device)
    trim_index = speed_index.clamp_max(slots.trim_speed.shape[1] - 1)
    local = torch.where(endpoint[:, None], slots.endpoint_state, slots.trim_state[index, trim_index])
    controls = torch.where(endpoint[:, None], slots.endpoint_controls, slots.trim_controls[index, trim_index])
    position = local.new_zeros((len(rows), 3))
    # Plan-sim §8.4 default launch AGL. The fixture counts ground and model exits.
    position[:, 2] = 90.0
    rigid = start_rigid(position, torch.zeros_like(local[:, 0]), local)
    flight = body.state = body._measure(rigid, controls, torch.zeros_like(local[:, 0]), density(position[:, 2]), ~active)
    start_vel = flight.vel.clone()
    start_speed = flight.speed.clone()
    guarded = torch.cat((flight.pos, flight.vel), -1)
    start_load = flight.load.clone()
    goal_high, goal_low = start_load.new_ones(len(rows)), start_load.new_ones(len(rows))
    load_high, load_low = start_load.clone(), start_load.clone()
    high_tick, low_tick = torch.zeros_like(rows), torch.zeros_like(rows)
    high_ref, low_ref = goal_high.clone(), goal_low.clone()
    high_speed, low_speed = start_speed.clone(), start_speed.clone()
    exit_tick = torch.zeros_like(rows)
    limit_tick = torch.zeros_like(rows)
    exit_axes = torch.zeros_like(flight.exit_axes)

    vertical, lateral, ramp = local.new_tensor([profile[1:] for profile in profiles]).T
    vertical, lateral, ramp = (axis.repeat_interleave(n).repeat(n_speeds) for axis in (vertical, lateral, ramp))
    reversal = torch.tensor([case[0] == "descent_to_climb" for case in profiles], device=pool.device)
    reversal = reversal.repeat_interleave(n).repeat(n_speeds)
    course = torch.atan2(start_vel[:, 1], start_vel[:, 0])
    dt = 1 / GOAL_HZ  # Plan-sim §5.
    ticks = round(dt / pool.dt)
    for step in range(config.ramp_intervals + config.recovery_intervals):
        blend = min((step + 1) / config.ramp_intervals, 1)
        # Steps request a perpendicular bearing and a 45° flight-path angle.
        # Ramps vary the next increment inside the limiter's slew authority.
        # Ramping the raw target alone can saturate at the first sample and
        # make the guarded ramp indistinguishable from the guarded step.
        available = (flight.speed / slots.operational_speed_min).square().clamp(1, LOAD_MAX)
        normal = fraction * (available - 1)
        turn_rate = GRAVITY * (normal * (2 + normal)).sqrt() / flight.speed.clamp_min(slots.operational_speed_min)
        prior_course = torch.atan2(guarded[:, 4], guarded[:, 3])
        course_step = torch.where(ramp.bool(), prior_course - course + turn_rate * dt * blend * lateral,
                                  lateral * (pi / 2))
        bearing = course + course_step
        up = torch.where(reversal & (step >= config.ramp_intervals), -vertical, vertical)
        vertical_speed = torch.where(ramp.bool(), guarded[:, 5] + GRAVITY * normal * dt * blend * up,
                                     start_speed * up / (1 + up.square()).sqrt())
        horizontal = (start_speed.square() - vertical_speed.square()).clamp_min(0).sqrt()
        velocity = torch.stack((horizontal * bearing.cos(), horizontal * bearing.sin(), vertical_speed), -1)
        velocity = torch.where(((vertical == 0) & (lateral == 0))[:, None], start_vel, velocity)
        request = torch.cat((flight.pos + velocity * dt, velocity), -1)
        prior = guarded
        guarded = limit_goal(slots, flight, request, prior, dt, load_fraction=fraction,
                             max_load=LOAD_MAX, pilot_cfg=pilot.cfg)
        commanded = reference_load(prior[:, 3:], guarded[:, 3:], dt)
        goal_high = torch.where(active, goal_high.maximum(commanded), goal_high)
        goal_low = torch.where(active, goal_low.minimum(commanded), goal_low)
        for tick in range(step * ticks + 1, (step + 1) * ticks + 1):
            flight = body.step(pilot.act(slots, body.state, guarded), active)
            sample_ok = active & ~flight.nonfinite
            above = sample_ok & (flight.load > load_high)
            below = sample_ok & (flight.load < load_low)
            load_high = torch.where(above, flight.load, load_high)
            load_low = torch.where(below, flight.load, load_low)
            high_tick, low_tick = torch.where(above, tick, high_tick), torch.where(below, tick, low_tick)
            high_ref, low_ref = torch.where(above, commanded, high_ref), torch.where(below, commanded, low_ref)
            high_speed, low_speed = torch.where(above, flight.speed, high_speed), torch.where(below, flight.speed, low_speed)
            breach = sample_ok & ((flight.load > LOAD_MAX) | (flight.load < LOAD_MIN))
            limit_tick = torch.where(breach & (limit_tick == 0), tick, limit_tick)
            exit_axes |= active[:, None] & flight.exit_axes
            invalid = active & (flight.exit_axes.any(-1) | flight.ground | flight.nonfinite)
            exit_tick = torch.where(invalid, tick, exit_tick)
            active = active & ~invalid

    def shaped(value):
        return value.view(n_speeds, n_profiles, n, *value.shape[1:]).transpose(0, 2).cpu().tolist()

    maneuver = (vertical != 0) | (lateral != 0)
    complete = (exit_tick == 0) & (~endpoint | slots.endpoint_ok) & maneuver

    def worst(error):
        values = torch.where(complete, error.clamp_min(0), -torch.inf)
        return values.view(n_speeds, n_profiles, n).amax((0, 1))

    upper_errors = worst(load_high - goal_high).cpu().tolist()
    lower_errors = worst(goal_low - load_low).cpu().tolist()
    return {
        "launch_speed": shaped(start_speed), "launch_load": shaped(start_load),
        "endpoint_trim_ok": slots.endpoint_ok[:n].cpu().tolist(),
        "v_omax": slots.operational_speed_max[:n].cpu().tolist(),
        "observation_ticks": (config.ramp_intervals + config.recovery_intervals) * ticks,
        "command_high": shaped(goal_high), "command_low": shaped(goal_low),
        "peak_high": shaped(load_high), "peak_low": shaped(load_low),
        "peak_high_tick": shaped(high_tick), "peak_low_tick": shaped(low_tick),
        "reference_at_high": shaped(high_ref), "reference_at_low": shaped(low_ref),
        "speed_at_high": shaped(high_speed), "speed_at_low": shaped(low_speed),
        "first_structural_tick": shaped(limit_tick), "model_exit_tick": shaped(exit_tick),
        "exit_axes": shaped(exit_axes),
        "positive_reference_p100_g": [None if error < 0 else LOAD_MAX - error for error in upper_errors],
        "negative_reference_p100_g": [None if error < 0 else LOAD_MIN + error for error in lower_errors],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", choices=SITES, action="append")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, help="limit rows attempted at bank loading")
    parser.add_argument("--speed", choices=SPEEDS, action="append")
    parser.add_argument("--trimmed-endpoint", action="store_true", help="bracket a converged trim below V_omax")
    parser.add_argument("--profile", choices=[case[0] for case in PROFILES], action="append")
    parser.add_argument("--fraction", type=float, action="append", required=True, help="load reserve fraction to measure")
    parser.add_argument("--out", required=True, type=Path, help="write per-batch JSON Lines to this path")
    args = parser.parse_args()
    if any(not 0 < fraction <= 1 for fraction in args.fraction):
        parser.error("--fraction must be in (0, 1]")
    torch.set_num_threads(args.threads)
    config = SweepConfig()
    speed_cases = tuple(SPEEDS.index(name) for name in (args.speed or SPEEDS))
    profiles = tuple(case for case in PROFILES if args.profile is None or case[0] in args.profile)
    pool_type = TrimmedEndpointPool if args.trimmed_endpoint else SweepPool
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", buffering=1) as output:
        for site in args.map or SITES:
            bank, density = SITES[site]
            started = perf_counter()
            pool = pool_type.load(args.device, bank=bank, rho=density, limit=args.limit)
            print(f"{site}: loaded {len(pool.bank)} decks in {perf_counter() - started:.1f} s", flush=True)
            for rows in pool.bank.split(config.designs_per_batch):
                hashes = [pool.hashes[row] for row in rows.tolist()]
                for fraction in args.fraction:
                    result = fly(pool, rows, fraction, config, speed_cases, profiles)
                    record = dict(site=site, density=density, bank_sha256=pool.bank_hash, reserve_fraction=fraction,
                                  dt=pool.dt, speed_cases=[SPEEDS[i] for i in speed_cases],
                                  profiles=[case[0] for case in profiles], designs=hashes,
                                  trimmed_endpoint=args.trimmed_endpoint)
                    print(json.dumps(record | result, allow_nan=False), file=output)
                print(f"{site}: completed through {hashes[-1]} in {perf_counter() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
