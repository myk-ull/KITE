"""Fit the 100 Hz reduced quad plant to recorded cfsim commands and truth."""

from __future__ import annotations

import argparse
import json
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from quadcopter.fit.fit_arx import atomic_save, read_card, sha256, shard_paths
from quadcopter.plant import DT, GRAVITY, Plant, PlantParams, PlantState, decode_rpyt

ROOT = Path(__file__).resolve().parents[2]
DIRECT = ("mass", "thrust_scale", "tau_up", "tau_down", "drag_x", "drag_y", "drag_z")
INERTIA = ("Ixx", "Iyy", "Izz")
TAUS = ("tau_roll", "tau_pitch", "tau_yaw")
GROUPS = ("pos_m", "vel_m_s", "rpy_deg", "body_rates_deg_s")
TRUTH_FIELDS = ("truth_pos", "truth_vel", "truth_rpy", "truth_omega")
# J5 brief: these are open-loop prediction horizons at the MLP #2 command rate.
HORIZONS_S = (0.5, 1.0, 2.0)
HORIZONS = tuple(round(s / DT) for s in HORIZONS_S)
WINDOW_STRIDE = HORIZONS[1]  # OPEN: time between start rows, one of J5's scoring horizons.
# OPEN: search over reduced orders in plan-quad §5 and nearest whole-tick delays.
# cfsim params.py uplink transit is 1–8 ms plus jitter and shared radio service,
# so the candidates bracket zero versus one 10 ms tick for the lumped delay.
CANDIDATES = ((1, 0, False), (1, 1, False), (2, 0, False), (2, 1, False), (2, 0, True), (2, 1, True))
# OPEN: optimization budget and seed. Trim conditioning uses the ±3% motor-scale prior
# from external/cfsim/cfsim/params.py mscale1–4 (research.md §9). Trim is unbounded.
FIT_BATCH = 256
FIT_ITERATIONS = 72
LEARNING_RATE = 0.035
FIT_SEED = 0
TRIM_UNIT = 0.03
# Use all three horizons, emphasizing the shorter rollouts during candidate search.
FIT_HORIZON_CYCLE = (HORIZONS[0], HORIZONS[1], HORIZONS[0], HORIZONS[2])  # OPEN: fit objective sampling.
VALIDATION_BATCH = 1024  # OPEN: offline memory/throughput setting.


@dataclass(frozen=True)
class Windows:
    truth: torch.Tensor            # (W,H+1,12), room positions/velocities, FLU rad and rad/s
    action: torch.Tensor           # (W,H,4), cflib commands
    previous_action: torch.Tensor  # (W,delay,4), action before the start row
    initial_thrust: torch.Tensor   # (W,), estimate using only truth at or before the start row
    physical: torch.Tensor         # (W,P), cfsim parameter rows

    @classmethod
    def load(cls, paths):
        batches = []
        longest = HORIZONS[-1]
        max_delay = max(delay for _, delay, _ in CANDIDATES)
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                lengths = data["valid_steps"]
                t, episode = np.nonzero(
                    np.arange(0, lengths.max() - longest, WINDOW_STRIDE)[:, None] + longest < lengths
                )
                if not t.size:
                    continue
                start = t * WINDOW_STRIDE
                # Complete windows before contact. Row k describes state before action k.
                rows = start[:, None] + np.arange(longest + 1)
                prev_rows = np.maximum(start[:, None] + np.arange(-max_delay, 0), 0)
                lanes = episode[:, None]
                fields = {name: data[name] for name in TRUTH_FIELDS}
                truth = np.concatenate([fields[name][rows, lanes] for name in TRUTH_FIELDS], axis=-1)
                actions = data["action"]
                history = actions[prev_rows, lanes].copy()
                history[prev_rows == start[:, None]] = 0.0
                physical = data["params"][episode]
                names = data["param_names"].tolist()
                previous_velocity = fields["truth_vel"][np.maximum(start - 1, 0), episode]
                initial = infer_thrust(truth[:, 0], previous_velocity, physical, names, start == 0)
                batches.append((truth, actions[rows[:, :-1], lanes], history, initial, physical))
        if not batches:
            raise ValueError("No complete 2 s pre-contact windows")
        return cls(*(torch.from_numpy(np.concatenate(parts).astype(np.float32, copy=False))
                     for parts in zip(*batches)))

    def batch(self, index, device, ticks):
        return (
            self.truth[index, :ticks + 1].transpose(0, 1).contiguous().to(device),
            self.action[index, :ticks].transpose(0, 1).contiguous().to(device),
            self.previous_action[index].to(device),
            self.initial_thrust[index].to(device),
            self.physical[index].to(device),
        )


def infer_thrust(state, previous_velocity, physical, names, at_spawn):
    """Project the backward acceleration onto body z and undo body-z drag."""
    m = physical[:, names.index("mass")]
    drag = physical[:, names.index("drag_z")]
    roll, pitch, yaw = state[:, 6:9].T
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    body_z = np.column_stack((cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr))
    velocity = state[:, 3:6]
    acceleration = (velocity - previous_velocity) / DT
    acceleration[:, 2] += GRAVITY
    force = np.sum((m[:, None] * acceleration + drag[:, None] * previous_velocity) * body_z, axis=1)
    # Collective force is nonnegative. At spawn the generator initializes the rotors to hover.
    return np.where(at_spawn, m * GRAVITY, np.maximum(force, 0.0))


def matched_params(base, physical, names, nominal_inertia):
    cols = {name: physical[:, names.index(name)] for name in (*DIRECT, *INERTIA)}
    # Time scales for a fixed-stiffness roll/pitch response scale with sqrt(inertia);
    # the first-order yaw-rate time constant scales with inertia (plant.py sample).
    ratios = torch.stack([cols[name] / ref for name, ref in zip(INERTIA, nominal_inertia)], dim=1)
    factors = (ratios[:, 0].sqrt(), ratios[:, 1].sqrt(), ratios[:, 2])
    return replace(
        base, **{name: cols[name] for name in DIRECT},
        **{name: getattr(base, name) * factor for name, factor in zip(TAUS, factors)},
    )


def euler_rates(rpy, omega):
    roll, pitch = rpy[:, :2].unbind(1)
    wx, wy, wz = omega.unbind(1)
    sr, cr = roll.sin(), roll.cos()
    yaw_rate = (sr * wy + cr * wz) / pitch.cos()
    return torch.stack((wx + pitch.sin() * yaw_rate, cr * wy - sr * wz, yaw_rate), dim=1)


def initialize(params, first, history, thrust):
    n, device = first.shape[0], first.device
    plant = Plant(params, n, device)
    pos, vel, rpy, omega = first.split(3, dim=-1)
    plant.state = PlantState(pos, vel, rpy, omega, torch.zeros(n, dtype=torch.long, device=device), thrust)
    rates = euler_rates(rpy, omega)
    plant._yaw_rate = rates[:, 2]
    plant._rp_stage = rpy[:, :2] + rates[:, :2] * torch.stack((params.tau_roll, params.tau_pitch), dim=1)
    delay = params.attitude_delay_ticks
    if delay:
        plant._delay = deque(decode_rpyt(row)[:, :2] for row in history[:, -delay:].unbind(1))
    return plant


def residual(predicted, actual):
    pos, vel, rpy, omega = predicted
    delta_rpy = rpy - actual[:, 6:9]
    wrapped = torch.atan2(delta_rpy.sin(), delta_rpy.cos())
    return torch.cat((pos - actual[:, :3], vel - actual[:, 3:6], wrapped, omega - actual[:, 9:]), dim=1)


def rollout(base, batch, captures, names, nominal_inertia):
    truth, commands, history, thrust, physical = batch
    params = matched_params(base, physical, names, nominal_inertia)
    plant = initialize(params, truth[0], history, thrust)
    errors = []
    for k, command in enumerate(commands.unbind(0), start=1):
        state = plant.step(command)
        if k in captures:
            errors.append(residual((state.pos, state.vel, state.rpy, state.omega), truth[k]))
    return torch.stack(errors), plant.state.status


def base_from_weights(nominal, candidate, coeff):
    order, delay, damping = candidate
    return replace(
        nominal,
        **{name: getattr(nominal, name) * coeff[i:i + 1].exp() for i, name in enumerate(TAUS)},
        thrust_gain=coeff[3:4].exp(),
        thrust_trim=TRIM_UNIT * coeff[4:5],
        attitude_order=order,
        attitude_delay_ticks=delay,
        attitude_damping=coeff[5:6].exp() if damping else None,
        thrust_lag_on_speed=True,
        drafts_enabled=False,
    )


def normalize(windows):
    """Use fit-set RMS signals to put the four groups on comparable scales."""
    truth = windows.truth
    # The signal scale for absolute positions is displacement over the first scoring horizon.
    pos = truth[:, HORIZONS[0], :3] - truth[:, 0, :3]
    signal = torch.cat((pos, truth[:, HORIZONS[0], 3:]), dim=-1)
    rms = signal.square().mean(dim=0).sqrt()
    return torch.where(rms > 0, rms, 1.0)


def fit(nominal, candidate, windows, scale, names, inertia, device, iterations):
    rng = torch.Generator().manual_seed(FIT_SEED)
    coeff = torch.zeros(6, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([coeff], lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations)
    # First-order trial starts at the nominal second-order model's mean lag (two poles).
    if candidate[0] == 1:
        with torch.no_grad():
            coeff[:2].fill_(np.log(nominal.attitude_order))
    start = perf_counter()
    for step in range(iterations):
        ticks = FIT_HORIZON_CYCLE[step % len(FIT_HORIZON_CYCLE)]
        samples = torch.randint(windows.truth.shape[0], (FIT_BATCH,), generator=rng)
        batch = windows.batch(samples, device, ticks)
        params = base_from_weights(nominal, candidate, coeff)
        available = tuple(horizon for horizon in HORIZONS if horizon <= ticks)
        errors, _ = rollout(params, batch, available, names, inertia)
        loss = (errors / scale).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss for {candidate} at iteration {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step == 0 or step + 1 == iterations or (step + 1) % max(1, iterations // 4) == 0:
            print(f"plant {candidate} iteration {step + 1}/{iterations}, "
                  f"{ticks * DT:.1f} s loss {loss.item():.5f}, {perf_counter() - start:.1f} s", flush=True)
    return base_from_weights(nominal, candidate, coeff.detach())


@torch.no_grad()
def evaluate(base, windows, scale, names, inertia, device):
    n = windows.truth.shape[0]
    sums = torch.zeros((len(HORIZONS), 12), dtype=torch.float64)
    ended = 0
    for start in range(0, n, VALIDATION_BATCH):
        batch = windows.batch(slice(start, start + VALIDATION_BATCH), device, HORIZONS[-1])
        errors, status = rollout(base, batch, HORIZONS, names, inertia)
        sums += errors.cpu().double().square().sum(dim=1)
        ended += int((status != 0).sum())
    rms = (sums / n).sqrt()
    score = float((rms / scale.cpu()).square().mean().sqrt())
    # Report attitude and body rates in human-readable units. Fit uses radians.
    rms[:, 6:] = rms[:, 6:].rad2deg()
    return {
        "normalized_endpoint_rmse": score,
        "windows": n,
        "plant_terminal_windows_by_2s": ended,
        "endpoint_rmse_by_horizon_s": {
            str(s): {name: axes.tolist() for name, axes in zip(GROUPS, error.reshape(4, 3))}
            for s, error in zip(HORIZONS_S, rms)
        },
    }


def rise_statistics(samples):
    """Crossings of 10% and 90% of the measured change, following cfsim compare/metrics.py."""
    time = DT * np.arange(samples.shape[0])
    # cfsim compare/metrics.py uses the last 20% of the held step to estimate steady state.
    level = samples[time >= 0.8 * time[-1]].mean(axis=0)
    span = level - samples[0]
    good = np.isfinite(samples).all(axis=0) & (span != 0)
    normalized = (samples[:, good] - samples[0, good]) / span[good]
    crossings = []
    for fraction in (0.1, 0.9):  # 10–90% rise-time definition in cfsim compare/metrics.py.
        crossed = normalized >= fraction
        column = np.arange(normalized.shape[1])
        first = crossed.argmax(axis=0)
        # The first sample is the baseline and cannot cross a positive threshold.
        previous = np.maximum(first - 1, 0)
        y0, y1 = normalized[previous, column], normalized[first, column]
        time_at_level = np.full(first.shape, np.nan)
        valid = crossed.any(axis=0) & (y0 != y1)
        time_at_level[valid] = DT * (previous[valid] + (fraction - y0[valid]) / (y1[valid] - y0[valid]))
        crossings.append(time_at_level)
    rise = crossings[1] - crossings[0]
    # 10/50/90 is the reported population summary, not a fit gate.
    quantiles = np.quantile(rise[np.isfinite(rise)], (0.1, 0.5, 0.9)).tolist() if np.isfinite(rise).any() else None
    return {"rise_s_p10_p50_p90": quantiles, "crossed": int(np.isfinite(rise).sum())}


@torch.no_grad()
def measure_steps(base, val_paths, names, inertia, card, device):
    from cfsim.env import CFEnv

    from quadcopter.fit.gen_cfsim import reset_air

    rows = []
    for path in val_paths:
        with np.load(path, allow_pickle=False) as data:
            rows.append(data["params"])
    physical = np.concatenate(rows)
    n = physical.shape[0]
    repeated = np.tile(physical, (3, 1))
    # cfsim compare/manoeuvres.py: 0.5 s pre-hover, +10 degree roll or pitch for 1 s
    # with thrust / cos, and +60 deg/s cflib yaw command for 1.5 s.
    settle = round(0.5 / DT)
    hold = (round(1.0 / DT), round(1.0 / DT), round(1.5 / DT))
    ticks = settle + max(hold)
    env = CFEnv(
        repeated.shape[0], seed=card["splits"]["val"]["episode_seed_range"][0],
        cmd_hz=card["env"]["cmd_hz"], spawn="air", spawn_yaw="0", auto_reset=False,
        randomize=True, firmware=card["env"]["firmware"], extras=card["env"]["extras"],
        drones_on_dongle=card["env"]["drones_on_dongle"], drones_per_world=1,
        max_time_s=ticks * DT,
    )
    # Center the short pulses horizontally. Use the top of J2's 0.3–1.0 m spawn band for floor clearance.
    pos = np.zeros((3 * n, 3))
    pos[:, 2] = card["generation_spawn_height_room_m"][1]
    reset_air(env, card["splits"]["val"]["episode_seed_range"][0], {"params": repeated, "start_pos": pos})
    thrust = env.params.hover_thrust_u16()
    action = np.zeros((3 * n, 4))
    action[:, 3] = thrust

    params = matched_params(base, torch.as_tensor(repeated, dtype=torch.float32, device=device), names, inertia)
    plant = Plant(params, 3 * n, device)
    initial = torch.as_tensor(pos, dtype=torch.float32, device=device)
    plant.reset(torch.ones(3 * n, dtype=torch.bool, device=device), initial,
                torch.zeros_like(initial), torch.zeros(3 * n, device=device), randomize=False)
    cfsim_trace = []
    plant_trace = []
    paired = np.ones((3, n), dtype=bool)
    for tick in range(ticks + 1):
        state = plant.state
        truth = env.truth()
        cfsim_trace.append(np.stack((truth["rpy"][:n, 0], truth["rpy"][n:2*n, 1], truth["omega"][2*n:, 2])))
        plant_trace.append(torch.stack((state.rpy[:n, 0], state.rpy[n:2*n, 1], state.omega[2*n:, 2])).cpu().numpy())
        if tick == ticks:
            break
        action[:, :3] = 0
        action[:, 3] = thrust
        if settle <= tick < settle + hold[0]:
            action[:n, 0] = 10
            action[n:2*n, 1] = 10
            action[:2*n, 3] /= np.cos(np.deg2rad(10))
        if settle <= tick < settle + hold[2]:
            action[2*n:, 2] = 60
        _, _, term, _, _ = env.step(action)
        plant_state = plant.step(torch.as_tensor(action, dtype=torch.float32, device=device))
        status = term.reshape(3, n) | (plant_state.status != 0).cpu().numpy().reshape(3, n)
        for i, h in enumerate(hold):
            if tick < settle + h:
                paired[i] &= ~status[i]
    plant_trace, cfsim_trace = np.asarray(plant_trace), np.asarray(cfsim_trace)
    return {
        name: {
            "paired_episodes": int(paired[i].sum()), "attempted_episodes": n,
            "cfsim": rise_statistics(cfsim_trace[settle:settle + hold[i] + 1, i, paired[i]]),
            "plant": rise_statistics(plant_trace[settle:settle + hold[i] + 1, i, paired[i]]),
        }
        for i, name in enumerate(("roll_10_deg", "pitch_10_deg", "yaw_rate_60_deg_s"))
    }


def main():
    from cfsim.params import PARAM_NAMES, PARAM_NOMINAL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/quad/cfsim")
    parser.add_argument("--nominal", type=Path, default=ROOT / "quadcopter/models/nominal.plant.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "quadcopter/models/fitted_v1.plant.pt")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--iterations", type=int, default=FIT_ITERATIONS)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    torch.set_num_threads(1)  # Small batched elementwise ops, avoid CPU thread-pool dispatch overhead.
    start = perf_counter()
    card_path, card = read_card(args.data)
    names = card["param_names"]
    nominal = PlantParams.load(args.nominal, args.device)
    inertia = [float(PARAM_NOMINAL[PARAM_NAMES.index(name)]) for name in INERTIA]
    fit_paths = shard_paths(args.data, card, "fit")
    val_paths = shard_paths(args.data, card, "val")
    training = Windows.load(fit_paths)
    validation = Windows.load(val_paths)
    scale = normalize(training).to(args.device)
    print(f"Loaded {training.truth.shape[0]} fit and {validation.truth.shape[0]} val windows", flush=True)
    nominal_metrics = evaluate(nominal, validation, scale, names, inertia, args.device)
    print(f"Nominal normalized val RMSE: {nominal_metrics['normalized_endpoint_rmse']:.5f}", flush=True)
    candidates = []
    for candidate in CANDIDATES:
        params = fit(nominal, candidate, training, scale, names, inertia, args.device, args.iterations)
        metrics = evaluate(params, validation, scale, names, inertia, args.device)
        print(f"Plant {candidate} normalized val RMSE: {metrics['normalized_endpoint_rmse']:.5f}", flush=True)
        candidates.append((candidate, params, metrics))
    candidate, selected, metrics = min(candidates, key=lambda row: row[2]["normalized_endpoint_rmse"])
    print(f"Selected plant {candidate}; measuring rise times on validation parameter rows", flush=True)
    steps = measure_steps(selected, val_paths, names, inertia, card, args.device)
    source_hashes = {
        card_path.name: sha256(card_path),
        args.nominal.name: sha256(args.nominal),
        "quadcopter/plant.py": sha256(ROOT / "quadcopter/plant.py"),
        "quadcopter/fit/fit_plant.py": sha256(__file__),
        "quadcopter/fit/fit_arx.py": sha256(Path(__file__).with_name("fit_arx.py")),
        "external/cfsim/cfsim/params.py": sha256(ROOT / "external/cfsim/cfsim/params.py"),
        "quadcopter/fit/gen_cfsim.py": sha256(ROOT / "quadcopter/fit/gen_cfsim.py"),
    }
    source_hashes.update({path.name: sha256(path) for path in fit_paths + val_paths})
    made_by = f"python -m quadcopter.fit.fit_plant --device {args.device} --iterations {args.iterations}"
    if args.data != ROOT / "runs/quad/cfsim":
        made_by += f" --data {args.data}"
    if args.nominal != ROOT / "quadcopter/models/nominal.plant.pt":
        made_by += f" --nominal {args.nominal}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staged = args.out.with_suffix(".pt.staged")
    selected.save(staged, source_sha256=source_hashes, made_by=made_by)
    model = torch.load(staged, weights_only=True)
    model["metadata"]["data_card_sha256"] = source_hashes[card_path.name]
    model["metadata"]["validation"] = metrics
    atomic_save(model, staged)
    # Read through the runtime loader before publishing for other jobs.
    loaded = PlantParams.load(staged, args.device)
    params = {key: float(value) for key, value in model["tensors"].items()}
    report = {
        "format": 1,
        "source_sha256": source_hashes,
        "data_card_sha256": source_hashes[card_path.name],
        "made_by": made_by,
        "plant_sha256": sha256(staged),
        "fit_description": "Differentiable CPU/MPS 100 Hz open-loop prediction error through Plant.step, "
                           "driven by recorded MLP #2 commands. Adam fits the continuous parameters on fit only. "
                           "Order/delay picked by normalized per-axis endpoint RMSE on val. "
                           "Draft disturbances are unobserved in the recorded data and the deterministic fit uses zero drafts.",
        "windowing": "Start every 1 s, with complete 2 s pre-contact truth available. "
                     "Initialize pose, velocity and body rates from the start row; use the previous velocity "
                     "for collective force and previous setpoints for the delay. No future truth enters initialization.",
        "fit_windows": training.truth.shape[0],
        "fit_horizon_schedule_s": [h * DT for h in FIT_HORIZON_CYCLE],
        "fit_iterations_per_candidate": args.iterations,
        "fit_batch_size": FIT_BATCH,
        "fit_seed": FIT_SEED,
        "fit_signal_scale_xyz": {name: values.tolist() for name, values in zip(
            ("pos_m", "vel_m_s", "rpy_rad", "body_rates_rad_s"), scale.cpu().reshape(4, 3)
        )},
        "episode_mapping": {
            "direct": list(DIRECT), "roll_tau": "tau_roll * sqrt(Ixx / nominal_Ixx)",
            "pitch_tau": "tau_pitch * sqrt(Iyy / nominal_Iyy)", "yaw_tau": "tau_yaw * Izz / nominal_Izz",
            "nominal_inertia_kg_m2": dict(zip(INERTIA, inertia)),
        },
        "selected": {**model["config"], "fitted_damping": loaded.attitude_damping is not None, "yaw_order": 1},
        "parameters": params,
        "nominal_validation": nominal_metrics,
        "validation": metrics,
        "val_candidates": [
            {"order": choice[0], "delay_ticks": choice[1], "fitted_damping": choice[2],
             "normalized_endpoint_rmse": row["normalized_endpoint_rmse"]}
            for choice, _, row in candidates
        ],
        "val_attitude_steps": steps,
        "open": [
            "Identify draft disturbances, which the recorded actions and truth cannot isolate from other plant errors.",
            "Calibrate large yaw commands with fit-set excitation; the recorded tracking commands mainly hold heading.",
            "Validate closed-loop fidelity in J6.",
        ],
        "elapsed_s": round(perf_counter() - start, 2),
    }
    summary = args.out.with_suffix(".json")
    summary_tmp = summary.with_suffix(".json.tmp")
    summary_tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary_tmp.replace(summary)
    staged.replace(args.out)
    print(f"Wrote {args.out} and {summary}")
    print(json.dumps({"selected": report["selected"], "parameters": params, "validation": metrics,
                      "val_attitude_steps": steps}, indent=2))


if __name__ == "__main__":
    main()
