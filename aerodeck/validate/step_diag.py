"""Diagnose the fixed-wing bank step test on CPU without changing its gate."""

import argparse
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch

from aerodeck.grammar import RAW_FIELDS, design_hash
from aerodeck.runtime import DeckBuilder
from aerodeck.runtime import builder as runtime_builder
from aerodeck.runtime import sim
from aerodeck.runtime.deck import GRAVITY
from aerodeck.runtime.dynamics import gravity_body
from aerodeck.validate import confirm

# Job L sampling design and density sweep.
DENSITIES = (1.1117, 1.1705, 1.225)
FAMILY_COUNTS = {"conventional": 10, "tandem": 5, "twin-fin": 5}
DEFAULT_BANK = confirm.ROOT / "fixedwing/bank/bank_v0.pt"


def sample_bank(bank, seed):
    if tuple(bank["raw_fields"]) != tuple(RAW_FIELDS):
        raise ValueError("bank raw field order differs from the design grammar")
    rng = torch.Generator().manual_seed(seed)
    selected = []
    for family, count in FAMILY_COUNTS.items():
        rows = [i for i, label in enumerate(bank["layout_family"]) if label == family]
        if len(rows) < count:
            raise ValueError(f"{family} has only {len(rows)} rows, expected at least {count}")
        selected.extend(rows[i] for i in torch.randperm(len(rows), generator=rng)[:count].tolist())
    raw = bank["raw"][selected]
    if design_hash(raw.numpy()) != [bank["design_hash"][i] for i in selected]:
        raise ValueError("sample hashes differ from the bank")
    if not all(bank["gate_flags"][key][selected].all() for key in ("trusted", *confirm.GATES)):
        raise ValueError("sample contains rows that failed the original surrogate bank gate")
    return selected, raw


def step_details(deck, state, controls, gain, rho, *, return_outside):
    """Record the production flight and explain its per-speed verdict."""
    flew = sim.fly
    evaluate = deck.evaluate
    a_grid, b_grid, v_grid = deck._static_interp.axes
    v_power, _ = deck._power_interp.axes
    speed_min = torch.full_like(state[..., 0], torch.inf)
    speed_max = torch.full_like(speed_min, -torch.inf)
    exit_reasons = {name: torch.zeros_like(speed_min, dtype=torch.bool)
                    for name in ("below_v", "above_v", "alpha", "beta", "other_lookup")}
    result = None

    def observed_evaluate(speed, alpha, beta, *args, **kwargs):
        computed = evaluate(speed, alpha, beta, *args, **kwargs)
        speed_min.copy_(torch.minimum(speed_min, speed))
        speed_max.copy_(torch.maximum(speed_max, speed))
        below = speed < torch.maximum(v_grid[0], v_power[0])
        above = speed > torch.minimum(v_grid[-1], v_power[-1])
        a_exit = (alpha < a_grid[0]) | (alpha > a_grid[-1])
        b_exit = (beta < b_grid[0]) | (beta > b_grid[-1])
        for name, flag in zip(exit_reasons, (
            below, above, a_exit, b_exit, computed[2] & ~(below | above | a_exit | b_exit),
        ), strict=True):
            exit_reasons[name].logical_or_(flag)
        return computed

    def record_flight(*args, **kwargs):
        nonlocal result
        with patch.object(deck, "evaluate", observed_evaluate):
            result = flew(*args, **kwargs)
        return result

    with patch.object(sim, "fly", record_flight):
        passed, outside = sim.step_test(deck, state, controls, gain, rho, return_outside=True)
    if result is None:
        raise RuntimeError("step_test no longer calls fly")
    attitude = sim.roll_pitch(result.history[..., 6:10]) - state[..., 6:]
    active = (result.times >= sim.STEP_START) & (result.times <= sim.STEP_END)
    peak = attitude[active].amax(0)
    errors = (sim.to_local(result.final) - state).abs()
    trim_speed = state[..., :3].norm(dim=-1)
    speed_error = errors[..., :3].norm(dim=-1)
    checks = {
        "tracked": (peak >= sim.STEP_ANGLE * sim.STEP_TRACKING_FRACTION).all(-1),
        "settled_speed": speed_error <= sim.STEP_SPEED_FRAC_TOL * trim_speed,
        "settled_rates": errors[..., 3:6].amax(-1) <= sim.STEP_RATE_TOL,
        "settled_attitude": errors[..., 6:].amax(-1) <= sim.STEP_ANGLE_TOL,
        "finite": result.finite,
        "in_grid": ~outside,
    }
    if not torch.equal(passed, torch.stack(tuple(checks.values())).all(0)):
        raise RuntimeError("step-test diagnostics differ from the runtime verdict")
    details = {
        "checks": {key: flag.tolist() for key, flag in checks.items()},
        "tracking_peak_deg": peak.rad2deg().tolist(),
        "recovery_velocity_error_pct": (100 * speed_error / trim_speed).tolist(),
        "recovery_rates_deg_s": errors[..., 3:6].rad2deg().tolist(),
        "recovery_attitude_error_deg": errors[..., 6:].rad2deg().tolist(),
        "lookup_min_speed_m_s": speed_min.tolist(),
        "lookup_max_speed_m_s": speed_max.tolist(),
        "lookup_exit_reasons": {key: flag.tolist() for key, flag in exit_reasons.items()},
    }
    return ((passed, outside) if return_outside else passed), details


def diagnose(build, *, limit_top=None):
    """Run the builder gate and collect diagnostics for its actual attempted rows."""
    flight = {}
    envelope = runtime_builder.envelope

    def limited_envelope(deck, rho, *, tier1_covered_envelope):
        speeds, descriptors = envelope(deck, rho, tier1_covered_envelope=tier1_covered_envelope)
        top = limit_top(deck, speeds)
        fractions = torch.linspace(0, 1, speeds.shape[-1], device=speeds.device, dtype=speeds.dtype)
        capped = torch.lerp(speeds[:, :1], top, fractions)
        return torch.where(top < speeds[:, -1:], capped, speeds), descriptors

    def stepped(deck, state, controls, gain, rho, *, return_outside=False):
        if flight:
            raise RuntimeError("expected one batched step-test call per deck build")
        verdict, details = step_details(deck, state, controls, gain, rho, return_outside=return_outside)
        flight.update(details)
        return verdict

    with patch.object(runtime_builder, "step_test", stepped):
        if limit_top is None:
            deck = build()
        else:
            with patch.object(runtime_builder, "envelope", limited_envelope):
                deck = build()

    labels = deck.labels
    trim = deck.trim
    force, moment, _ = deck.evaluate(trim.speed, trim.alpha, trim.beta, trim.state[..., 3:6],
                                    trim.controls[..., :-1], trim.controls[..., -1], deck.rho, dynamic=False)
    weight = deck.mass[:, None, None] * GRAVITY
    gravity = gravity_body(trim.state[..., 6], trim.state[..., 7])
    force_residual = force / weight + gravity / GRAVITY
    moment_residual = moment / (weight * deck.refs[:, None, (1, 2, 1)])
    upper_throttle = deck._power_interp.axes[1][-1]
    power_grid = deck.power["thrust"]
    thrust_at_duties, _ = deck.power_at(
        trim.speed[..., None].expand(-1, -1, power_grid.shape[-1]),
        deck._power_interp.axes[1].expand(*trim.speed.shape, -1),
    )
    thrust_at_trim, _ = deck.power_at(trim.speed, trim.controls[..., -1])
    thrust_reserve = thrust_at_duties[..., 0].amax(-1) - thrust_at_trim[..., 0]
    limits = torch.where(deck.deflection_max > 0, deck.deflection_max, torch.inf)
    surface_utilization = (trim.controls[..., :-1].abs() / limits[:, None]).amax(-1)
    outcomes = []
    j = 0
    for i, attempted in enumerate(labels["step_test_attempted"].all(-1).tolist()):
        speeds = deck.trim.speed[i].tolist()
        outcome = {
            "trim_speed_m_s": speeds,
            "top_grid_margin_m_s": float(deck._static_interp.axes[2][-1]) - max(speeds),
            "trim_ok": deck.trim.ok[i].tolist(),
            "trim_outside": deck.trim.outside[i].tolist(),
            "trim_throttle": deck.trim.controls[i, :, -1].tolist(),
            "trim_throttle_limit": (trim.controls[i, :, -1] == upper_throttle).tolist(),
            "trim_thrust_reserve_n": thrust_reserve[i].tolist(),
            "trim_max_surface_fraction": surface_utilization[i].tolist(),
            "trim_force_residual_body_weight_frac": force_residual[i].tolist(),
            "trim_moment_residual_scaled": moment_residual[i].tolist(),
            "mass_kg": float(deck.mass[i]),
            "cg_x_m": float(deck.cg[i, 0]),
            "stall_speed_m_s": float(deck.descriptors["stall_speed"][i]),
            "max_level_speed_m_s": float(deck.descriptors["max_level_speed"][i]),
            "max_level_speed_censored": bool(deck.descriptors["max_level_speed_censored"][i]),
            "envelope_covered": bool(deck.descriptors["envelope_covered"][i]),
            "tier1_linear": bool(labels["tier1_linear"][i]),
            "servo_rates_known": bool(labels["servo_rates_known"][i]),
            "lqr_ok": labels["lqr_ok"][i].tolist(),
            "tier1": bool(labels["tier1"][i]),
            "trusted": bool(deck.trusted[i]),
            "valid": bool(deck.valid[i]),
            "battery_fits": bool(deck.validity["battery_fits"][i]),
            "balance_ok": bool(deck.balance_ok[i]),
            "rk4_ok": bool(deck.eigenvalues[i].abs().amax() * confirm.DT_S <= confirm.RK4_LIMIT),
            "step_test_attempted": attempted,
            "step_test_outside": labels["step_test_outside"][i].tolist(),
            "step_test_ok": labels["step_test_ok"][i].tolist(),
        }
        if attempted:
            outcome.update({key: {name: value[j] for name, value in rows.items()}
                            if isinstance(rows, dict) else rows[j] for key, rows in flight.items()})
            j += 1
        outcomes.append(outcome)
    if flight and j != len(flight["lookup_min_speed_m_s"]):
        raise RuntimeError("attempted rows do not match recorded step flights")
    return deck, outcomes


def grid_headroom(deck, speeds):
    # REPORT.md fix 3 and runtime/envelope.py: reserve 5% of the upper knot.
    upper = deck._static_interp.axes[2][-1] * (1 - sim.STEP_SPEED_FRAC_TOL)
    return speeds[:, -1:].clamp(max=upper)


def compare_options(truth, capped, shortened):
    without_step = all(truth["trim_ok"]) and truth["tier1_linear"] and all(truth["lqr_ok"])
    tier1 = {
        "baseline": truth["tier1"],
        "cap_probe": capped["tier1"],
        "verified_midpoint": shortened["tier1"],
        "without_step": without_step,
    }
    physical_gates = ("valid", "battery_fits", "balance_ok", "rk4_ok")
    full = {name: passed and all(case[key] for key in physical_gates)
            for (name, passed), case in zip(tier1.items(), (truth, capped, shortened, truth), strict=True)}
    return {"tier1_screen": tier1, "with_physical_gates": full}


def sweep(confirmed, builder, raw, designs):
    rows, tables = confirmed["truth_rows"], confirmed["truth_tables"]
    if len(rows) != len(raw):
        available = set(rows.tolist())
        missing = [d["hash"] for i, d in enumerate(designs) if i not in available]
        raise RuntimeError(f"could not restore finite truth tables for {missing}")

    truth_builder = DeckBuilder(None, device="cpu")
    comparisons = []
    for rho in DENSITIES:
        # These are the same entry points and options as the bank builders.
        def truth_build():
            return truth_builder.build_from_tables(raw[rows], tables, rho=rho,
                                                   with_controller=True, with_step_test=True)

        truth, truth_cases = diagnose(truth_build)
        surrogate, surrogate_cases = diagnose(
            lambda: builder.build(raw[rows], rho=rho, with_controller=True, with_step_test=True))
        _, capped_cases = diagnose(truth_build, limit_top=grid_headroom)

        def verified_midpoint(_deck, speeds):
            # Use the existing O3 middle probe as an upper bracket only when
            # the low and middle trims pass and the polar's endpoint fails.
            solved = truth.trim.ok
            narrow = truth.descriptors["envelope_covered"] & solved[:, :-1].all(-1) & ~solved[:, -1]
            return torch.where(narrow[:, None], speeds[:, 1:2], speeds[:, -1:])

        _, shortened_cases = diagnose(truth_build, limit_top=verified_midpoint)
        power_max_difference = {key: float((truth.power[key] - surrogate.power[key]).abs().amax())
                                for key in ("thrust", "torque", "current", "power")}
        if comparisons:
            power_density_change = {key: float((truth.power[key] - reference_power[key]).abs().amax())
                                    for key in power_max_difference}
        else:
            reference_power = truth.power
            power_density_change = dict.fromkeys(power_max_difference, 0.0)
        comparisons.append({"rho": rho, "truth_rho": truth.rho, "surrogate_rho": surrogate.rho,
                            "powertrain_max_abs_difference": power_max_difference,
                            "powertrain_max_abs_change_from_first_density": power_density_change})
        for index, truth_case, surrogate_case, capped_case, shortened_case in zip(
            rows.tolist(), truth_cases, surrogate_cases, capped_cases, shortened_cases, strict=True,
        ):
            designs[index]["densities"].append({
                "rho": rho,
                "truth": truth_case,
                "surrogate": surrogate_case,
                "capped_truth": capped_case,
                "shortened_truth": shortened_case,
                "options": compare_options(truth_case, capped_case, shortened_case),
            })
        print(f"Measured rho={rho:g} for {len(rows)} designs", flush=True)
    return comparisons


def json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--checkpoint", type=Path, default=confirm.DEFAULT_CHECKPOINT)
    parser.add_argument("--trust-region", type=Path, default=confirm.DEFAULT_TRUST_REGION)
    parser.add_argument("--cache-dir", type=Path, default=confirm.DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=8, help="Job L CPU worker budget")
    parser.add_argument("--seed", type=int, default=0, help="Job D bank audit sampling seed")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    # Bank truth README recommends one BLAS thread per truth worker.
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    torch.set_num_threads(1)

    bank = torch.load(args.bank, map_location="cpu", weights_only=True)
    selected, raw = sample_bank(bank, args.seed)
    designs = [{"bank_row": i, "hash": bank["design_hash"][i], "layout": bank["layout_family"][i], "densities": []}
               for i in selected]
    print(f"Restoring {len(designs)} truth decks using {args.workers} CPU workers", flush=True)
    # Restore every bank-selected row via confirm's shared truth cache. Current
    # surrogate trust is measured below, independently of truth availability.
    confirmed = confirm._restore_tables(raw, args.cache_dir, args.workers, confirm.DEFAULT_BATCH_SIZE)
    builder = DeckBuilder(args.checkpoint, trust_region=args.trust_region, device="cpu")
    if builder.trust_region.checkpoint_sha256 != bank["checkpoint_sha256"]:
        raise ValueError("surrogate checkpoint differs from the bank")
    comparisons = sweep(confirmed, builder, raw, designs)
    with args.bank.open("rb") as stream:
        bank_sha = file_digest(stream, "sha256").hexdigest()
    with args.trust_region.open("rb") as stream:
        trust_sha = file_digest(stream, "sha256").hexdigest()
    report = {
        "bank_sha256": bank_sha, "bank_trust_region_sha256": bank["trust_region_sha256"],
        "trust_region_sha256": trust_sha, "checkpoint_sha256": bank["checkpoint_sha256"],
        "generator_version": confirm.schema.GENERATOR_VERSION, "schema_version": confirm.schema.SCHEMA_VERSION,
        "torch_version": str(torch.__version__), "seed": args.seed, "workers": args.workers,
        "comparisons": comparisons, "designs": designs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(json_value(report), indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
