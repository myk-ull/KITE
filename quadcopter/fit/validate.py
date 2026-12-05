"""Replay the cfsim test split and report matched QuadModel fidelity and throughput."""

from __future__ import annotations

import argparse
import json
import platform
import shlex
import sys
from dataclasses import dataclass, fields, replace
from hashlib import file_digest
from math import cos, radians, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from cfsim import state as cf_state
from cfsim.params import PARAM_NAMES, PARAM_NOMINAL, PIDX, CrazyflieParams, nominal_params
from runtime.mlp import MLPPolicy

from quadcopter.api import FittedQuad, QuadConfig
from quadcopter.estimate import EstimateParams
from quadcopter.fit.fit_plant import INERTIA, matched_params
from quadcopter.fit.gen_cfsim import BRAIN_TICKS, CMD_HZ, DEFAULT_OUT, MODEL_FILE, ROOT, Z_RANGE, read_replay
from quadcopter.fit.gen_cfsim import rollout as reference_rollout
from quadcopter.plant import CRASH_FLOOR, CRASH_TILT, NONFINITE, OK, PlantParams

MODELS = ROOT / "quadcopter/models"
ARX_PATH = ROOT / "runs/quad/fit/arx_v1.pt"
# docs/plan-quad.md §6 and cfsim plan-track.md T2.
TIMES_S = (2, 5, 10, 12)
TICKS = TIMES_S[-1] * CMD_HZ
RELATIVE_BAR = 1.2
RMSE_BAR_M = 0.05
TILT_COS = cos(radians(45))  # docs/plan-sim.md §10.2 instantaneous tilt event.
WILSON_Z = 1.95996398454  # Standard-normal quantile for a two-sided binomial 95% interval.
BENCH_SIZES = (1024, 4096, 16384)  # docs/plan-quad.md §6 V4.


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def matched_plant(base, cf, *, deterministic):
    """Replay physical rows through the same mapping used to fit the plant."""
    inertia = [float(PARAM_NOMINAL[PIDX[name]]) for name in INERTIA]
    physical = torch.as_tensor(cf.arr, dtype=torch.float32)
    params = matched_params(base, physical, PARAM_NAMES, inertia)
    return replace(params, drafts_enabled=False) if deterministic else params


def matched_estimate(config, cf):
    model = EstimateParams.load(config.estimate, scale_prior=config.estimate_entry)
    overrides = {
        name: torch.as_tensor(getattr(cf, name), dtype=torch.float32)
        for name in model.distributions
        if name in PARAM_NAMES
    }
    # cfsim init_state starts with perfect position. Per-episode Flow scale is stored as error.
    overrides["start_est_sigma"] = torch.zeros(cf.n, dtype=torch.float32)
    overrides["flow_scale"] = torch.as_tensor(1.0 + cf.est_vel_scale, dtype=torch.float32)
    return overrides


@dataclass
class Flight:
    estimate: np.ndarray
    truth: np.ndarray
    rpy: np.ndarray
    status: np.ndarray

    @property
    def survived(self):
        return self.status[-1] == 0


def cfsim_flight(data):
    origin = data["p0"].astype(np.float32)
    log = np.concatenate((data["log"], data["final_log"][None]), axis=0)
    truth = np.concatenate((data["truth_pos"], data["final_truth_pos"][None]), axis=0)
    rpy = np.concatenate((data["truth_rpy"], data["final_truth_rpy"][None]), axis=0)
    status = np.concatenate((np.zeros_like(data["status"][:1]), data["status"]), axis=0)
    return Flight(log[:, :, :3] + origin, truth, rpy, status)


class ReplayRandom:
    """Repeatable reset draws for one replay shard across both controllers."""

    def __init__(self, n, batch_seed):
        self.n = n
        self.generator = torch.Generator().manual_seed(batch_seed)

    def uniform(self, count):
        return torch.rand((self.n, count), dtype=torch.float32, generator=self.generator)

    def normal(self, count):
        return torch.randn((self.n, count), dtype=torch.float32, generator=self.generator)


@torch.inference_mode()
def quad_flight(config, base, cf, data, target, *, deterministic, device):
    n = target.shape[1]
    params = matched_plant(base, cf, deterministic=deterministic)
    overrides = matched_estimate(config, cf)
    quad = FittedQuad(
        config,
        n,
        device,
        plant_params=params,
        estimate_overrides=overrides,
        perfect_voltage=float(cf.bat_v_fixed[0]) if deterministic else None,
    )
    pos = torch.as_tensor(data["start_pos"], dtype=torch.float32, device=device)
    vel = torch.as_tensor(data["start_vel"], dtype=torch.float32, device=device)
    rng = ReplayRandom(n, int(data["batch_seed"]))
    out = quad.reset(torch.ones(n, device=device, dtype=torch.bool), pos, vel, rng)
    target = torch.from_numpy(target).to(device)
    point_shape = (TICKS + 1, n, 3)
    estimate = target.new_empty(point_shape)
    truth = target.new_empty(point_shape)
    rpy = target.new_empty(point_shape)
    status = torch.empty((TICKS + 1, n), dtype=torch.int64, device=device)
    for k in range(TICKS + 1):
        estimate[k], truth[k], rpy[k], status[k] = out.est_pos, out.truth_pos, out.truth_rpy, out.status
        if k < TICKS:
            out = quad.step(target[k])
    return Flight(*(arr.cpu().numpy() for arr in (estimate, truth, rpy, status)))


def arx_flight(model, cf, data, *, deterministic):
    from quadcopter.fit.fit_arx import rollout

    log = data["log"][0]
    target = np.concatenate((data["target"], data["target"][-1:]), axis=0)
    estimate = rollout(target, log[:, :3], model, initial_velocity=log[:, 3:6]) + data["p0"]
    if deterministic:
        return estimate, estimate

    # OPEN: the J5 checkpoint predicts estimate position only. Reconstruct a conditional
    # mean truth proxy using the cfsim Flow equation, matched parameters and initial bias.
    dt = 1.0 / CMD_HZ
    t = dt * np.arange(1, estimate.shape[0])[:, None]
    yaw = t * cf.est_yaw_drift
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    # cfsim estimator.py height multiplier and stationary bias initialization.
    height = estimate[1:, :, 2] - cf.z_rest
    gain = np.maximum(1.0, height / 0.5) * np.exp(-t / cf.est_vel_bias_tau)
    bias = np.column_stack((cf.est_vel_bias_x0, cf.est_vel_bias_y0)) * cf.est_vel_bias_sigma[:, None]
    delta = (np.diff(estimate[:, :, :2], axis=0) - dt * gain[:, :, None] * bias) / (1.0 + cf.est_vel_scale[:, None])
    dx, dy = delta[:, :, 0], delta[:, :, 1]
    room_delta = np.stack((cos_yaw * dx - sin_yaw * dy, sin_yaw * dx + cos_yaw * dy), axis=-1)
    truth = estimate.copy()
    truth[0, :, :2] = data["start_pos"][:, :2]
    truth[1:, :, :2] = truth[0, :, :2] + room_delta.cumsum(axis=0)
    return estimate, truth


def stack_flights(flights):
    return Flight(
        *(np.concatenate([getattr(flight, field.name) for flight in flights], axis=1) for field in fields(Flight))
    )


def ratio(part, whole):
    if whole == 0:
        return 1.0 if part == 0 else float("inf")
    return part / whole


def relative_score(value, enabled):
    if not enabled:
        return "—"
    return verdict(np.isfinite(value) and 1.0 / RELATIVE_BAR <= value <= RELATIVE_BAR)


def verdict(passed):
    return "PASS" if passed else "FAIL"


def row(*values):
    return "| " + " | ".join(str(item) for item in values) + " |"


def table(*labels):
    return [row(*labels), row(*("---" for _ in labels))]


def cm(value):
    return f"{value * 100:.2f}" if np.isfinite(value) else "—"


def wilson(count, n):
    rate = count / n
    square = WILSON_Z**2
    center = (rate + square / (2 * n)) / (1 + square / n)
    radius = WILSON_Z * sqrt(rate * (1 - rate) / n + square / (4 * n * n)) / (1 + square / n)
    return 0.0 if count == 0 else center - radius, 1.0 if count == n else center + radius


def tracking_table(reference, fitted, baseline, target, streams, paths, scored):
    lines = [
        "### V2a Estimate-space tracking",
        "",
        *table("Stream", "Paired survivors", "cfsim cm", "Fitted cm", "Ratio", "Bar", "ARX cm", "ARX ratio", "ARX bar"),
    ]
    window = slice(TIMES_S[0] * CMD_HZ, TICKS + 1)
    survivors = reference.survived & fitted.survived
    groups = [(name, streams == name) for name in np.unique(streams)]
    groups += [(f"paths / {name}", paths == name) for name in np.unique(paths) if name]
    for name, mask in groups:
        keep = mask & survivors
        if not keep.any():
            lines.append(row(name, 0, "—", "—", "—", "OPEN" if scored else "—", "—", "—", "—"))
            continue
        goal = target[window, keep, :3]
        values = [
            np.linalg.norm(flight[window, keep] - goal, axis=-1).mean(axis=0).mean()
            for flight in (reference.estimate, fitted.estimate)
        ]
        ref, fit = values
        metric = ratio(fit, ref)
        arx = np.linalg.norm(baseline[window, keep] - goal, axis=-1).mean() if baseline is not None else np.nan
        arx_ratio = ratio(arx, ref)
        lines.append(
            row(
                name,
                int(keep.sum()),
                cm(ref),
                cm(fit),
                f"{metric:.2f}",
                relative_score(metric, scored),
                cm(arx),
                f"{arx_ratio:.2f}" if baseline is not None else "—",
                relative_score(arx_ratio, scored) if baseline is not None else "—",
            )
        )
    return lines


def divergence_table(reference, fitted, baseline, scored):
    lines = [
        "### V2b Per-quad truth–estimate separation",
        "",
        *table(
            "Time s",
            "Paired live",
            "Quantile",
            "cfsim cm",
            "Fitted cm",
            "Ratio",
            "Bar",
            "ARX proxy cm",
            "ARX ratio",
            "ARX bar",
        ),
    ]
    for time in TIMES_S:
        k = time * CMD_HZ
        keep = (reference.status[k] == 0) & (fitted.status[k] == 0)
        for percentile in (50, 90):
            if not keep.any():
                lines.append(row(time, 0, f"p{percentile}", "—", "—", "—", "OPEN" if scored else "—", "—", "—", "—"))
                continue
            c, f = [
                np.percentile(np.linalg.norm((flight.truth[k] - flight.estimate[k])[keep], axis=-1), percentile)
                for flight in (reference, fitted)
            ]
            metric = ratio(f, c)
            a = (
                np.nan
                if baseline is None
                else np.percentile(np.linalg.norm((baseline[0][k] - baseline[1][k])[keep], axis=-1), percentile)
            )
            arx_ratio = ratio(a, c)
            lines.append(
                row(
                    time,
                    int(keep.sum()),
                    f"p{percentile}",
                    cm(c),
                    cm(f),
                    f"{metric:.2f}",
                    relative_score(metric, scored),
                    cm(a),
                    f"{arx_ratio:.2f}" if baseline is not None else "—",
                    relative_score(arx_ratio, scored) if baseline is not None else "—",
                )
            )
    return lines


def deterministic_table(reference, fitted, baseline, streams, scored):
    lines = [
        "### V2c Deterministic truth trajectory",
        "",
        *table("Stream", "Episodes", "Fitted 3-D RMSE cm", "Bar", "ARX RMSE cm", "ARX bar"),
    ]
    groups = [("all", np.ones(streams.size, dtype=bool))]
    groups += [(name, streams == name) for name in np.unique(streams)]
    for name, mask in groups:
        actual = reference.truth[1:, mask]
        error = np.sqrt(np.square(fitted.truth[1:, mask] - actual).sum(axis=-1).mean())
        arx_error = np.nan if baseline is None else np.sqrt(np.square(baseline[1:, mask] - actual).sum(axis=-1).mean())
        lines.append(
            row(
                name,
                int(mask.sum()),
                cm(error),
                verdict(error <= RMSE_BAR_M) if scored else "—",
                cm(arx_error),
                verdict(arx_error <= RMSE_BAR_M) if scored and baseline is not None else "—",
            )
        )
    lines += [
        "",
        (
            f"Terminal episodes by 12 s were {int((~reference.survived).sum())} for cfsim and "
            f"{int((~fitted.survived).sum())} for the fitted model. The RMSE includes their frozen tails."
        ),
    ]
    return lines


def event_table(reference, fitted, scored):
    n = reference.status.shape[1]

    def tilt(flight):
        return (np.cos(flight.rpy[:, :, 0]) * np.cos(flight.rpy[:, :, 1]) < TILT_COS).any(axis=0)

    events = (
        ("Tilt >45°", tilt(reference), tilt(fitted)),
        ("Any terminal status", ~reference.survived, ~fitted.survived),
        ("Floor crash", reference.status[-1] == cf_state.STATUS_CRASH_FLOOR, fitted.status[-1] == CRASH_FLOOR),
    )
    lines = [
        "### V2d Episode events",
        "",
        *table("Event", "cfsim count / %", "cfsim 95% CI", "Fitted count / %", "Bar"),
    ]
    for name, ref, fit in events:
        ref_count, fit_count = int(ref.sum()), int(fit.sum())
        low, high = wilson(ref_count, n)
        rate = fit_count / n
        lines.append(
            row(
                name,
                f"{ref_count}/{n} ({ref_count / n:.2%})",
                f"{low:.2%}–{high:.2%}",
                f"{fit_count}/{n} ({rate:.2%})",
                verdict(low <= rate <= high) if scored else "—",
            )
        )
    cf_names = dict(enumerate(cf_state.STATUS_NAMES))
    fitted_names = {OK: "running", CRASH_FLOOR: "crash_floor", CRASH_TILT: "crash_tilt", NONFINITE: "nonfinite"}
    lines += ["", *table("Source", "Terminal status", "Episodes")]
    for source, flight, names in (("cfsim", reference, cf_names), ("Fitted", fitted, fitted_names)):
        status, counts = np.unique(flight.status[-1, ~flight.survived], return_counts=True)
        lines += [row(source, names[int(code)], int(count)) for code, count in zip(status, counts)]
        if not status.size:
            lines.append(row(source, "None observed", 0))
    return lines


def timed(label, callback, *args, **kwargs):
    start = perf_counter()
    value = callback(*args, **kwargs)
    print(f"{label}: {perf_counter() - start:.2f} s", flush=True)
    return value


def validate(config, source, replays, baseline, device, *, scored):
    base = PlantParams.load(config.plant)
    policy = MLPPolicy.load(source)
    reference, fitted, arx, deterministic_ref, deterministic_fit, deterministic_arx = [], [], [], [], [], []
    all_targets, all_streams, all_paths = [], [], []
    for name, replay in replays:
        n = replay["target"].shape[1]
        if np.any(replay["psi0"] != 0) or not np.allclose(replay["p0"][:, :2], replay["start_pos"][:, :2]):
            raise ValueError(f"{name} is not a heading-zero cfsim air spawn")
        seed = int(replay["batch_seed"])
        for deterministic in (False, True):
            params = nominal_params(n).arr if deterministic else replay["params"]
            cf = CrazyflieParams(params)
            extras = "none" if deterministic else "default"
            recorded = timed(
                f"{name} cfsim ({extras})",
                reference_rollout,
                policy,
                seed,
                replay["seed"],
                TICKS,
                replay={**replay, "params": params},
                extras=extras,
            )
            target = recorded["target"].copy()
            target[:, :, :3] += recorded["p0"].astype(np.float32)
            twin = timed(
                f"{name} fitted ({extras})",
                quad_flight,
                config,
                base,
                cf,
                recorded,
                target,
                deterministic=deterministic,
                device=device,
            )
            linear = (
                None
                if baseline is None
                else timed(
                    f"{name} ARX ({extras})",
                    arx_flight,
                    baseline,
                    cf,
                    recorded,
                    deterministic=deterministic,
                )
            )
            if deterministic:
                deterministic_ref.append(cfsim_flight(recorded))
                deterministic_fit.append(twin)
                if linear is not None:
                    deterministic_arx.append(linear[1])
            else:
                reference.append(cfsim_flight(recorded))
                fitted.append(twin)
                if linear is not None:
                    arx.append(linear)
                all_targets.append(np.concatenate((target, target[-1:]), axis=0))
                all_streams.append(recorded["stream_type"])
                all_paths.append(recorded["path_type"])

    reference, fitted = stack_flights(reference), stack_flights(fitted)
    targets = np.concatenate(all_targets, axis=1)
    streams, paths = np.concatenate(all_streams), np.concatenate(all_paths)
    linear = tuple(np.concatenate(values, axis=1) for values in zip(*arx)) if arx else None
    ideal_linear = np.concatenate(deterministic_arx, axis=1) if deterministic_arx else None
    lines = []
    for section in (
        tracking_table(reference, fitted, None if linear is None else linear[0], targets, streams, paths, scored),
        divergence_table(reference, fitted, linear, scored),
        deterministic_table(
            stack_flights(deterministic_ref), stack_flights(deterministic_fit), ideal_linear, streams, scored
        ),
        event_table(reference, fitted, scored),
    ):
        lines += ["", *section]
    return lines


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def bench(config, devices, intervals):
    lines = ["", "### V4 QuadModel throughput", "", *table("Device", "Batch", "ms / tick", "ms / brain interval")]
    for device_name in devices:
        device = torch.device(device_name)
        for n in BENCH_SIZES:
            quad = FittedQuad(config, n, device)
            pos = torch.zeros((n, 3), dtype=torch.float32, device=device)
            pos[:, 2] = sum(Z_RANGE) / len(Z_RANGE)  # Midpoint of the J2 spawn band.
            vel = torch.zeros_like(pos)
            quad.reset(torch.ones(n, dtype=torch.bool, device=device), pos, vel, ReplayRandom(n, 0))
            goal = torch.cat((pos, vel), dim=1)
            for _ in range(BRAIN_TICKS):
                quad.step(goal)
            synchronize(device)
            start = perf_counter()
            for _ in range(intervals * BRAIN_TICKS):
                quad.step(goal)
            synchronize(device)
            brain_ms = (perf_counter() - start) * 1000 / intervals
            tick_ms = brain_ms / BRAIN_TICKS
            print(f"{device_name} N={n}: {tick_ms:.3f} ms/tick, {brain_ms:.3f} ms/brain interval", flush=True)
            lines.append(row(device_name, n, f"{tick_ms:.3f}", f"{brain_ms:.3f}"))
    return lines


def report_intro(args, card, replays, baseline, baseline_hash):
    first, last = card["splits"]["test"]["episode_seed_range"]
    episodes = sum(replay["target"].shape[1] for _, replay in replays)
    lines = [
        "# Quad model v1 validation",
        "",
        (
            f"{episodes} held-out episodes, seeds [{first}, {last}), through 12 s at 100 Hz. "
            "Both cfsim references use the J2 replay path with the exact frozen TEST target streams, including "
            "goal walks originally generated using MLP #2's estimate. MLP #1 uses those same targets."
        ),
        "",
        (
            f"Rollouts used {args.device}, with {args.threads} PyTorch CPU threads, PyTorch {torch.__version__} "
            f"and {platform.system()} {platform.machine()}. The throughput benchmark used {args.bench_intervals} "
            "synchronized ten-tick intervals after one warm-up interval, with only the quad model running. "
            "The thresholds in plan-sim §13.4 apply to the full simulator on the specified GPUs."
        ),
        "",
        (
            "V2a uses the mean 3-D distance from the available estimate to the target from 2 to 12 s, among "
            "episodes that survive in both simulators. V2b uses paired live lanes at each sample and 3-D separation. "
            f"The V2a and V2b ratio band is [{1 / RELATIVE_BAR:.3f}, {RELATIVE_BAR:.2f}]. "
            "The final tracking sample holds the last target for the endpoint. V2c uses Euclidean RMSE over "
            "1,200 post-command states and a 5 cm bar. V2d compares fitted rates to cfsim's Wilson 95% intervals."
        ),
        "",
        (
            "The default comparison uses J5's cfsim parameter mapping, including inertia-scaled attitude "
            "time constants, plus matching Flow, gyro and battery rows. "
            "It starts with zero estimate offset because J2's cfsim air-spawn was initialized that way. "
            "Noise realizations and radio timing differ. V2c uses cfsim's nominal parameters and extras "
            "`none`, which retains drag and rotor inertia, and the fitted model uses ideal current telemetry "
            "with cfsim's fixed voltage and drafts disabled."
        ),
        "",
        (
            "The fitted controller starts with its decoded hover thrust as previous action and seeds the shadow "
            "PID derivatives from the initial telemetry. Its bounded vertical velocity integral is initialized "
            "to produce the hover thrust at zero error. cfsim uses the stock replay helper's cold controller reset."
        ),
        "",
        f"Estimate checkpoint entry: `{args.estimate_entry}`.",
        "",
        (
            f"Command used with the cfsim Python environment: "
            f"`{shlex.join(['python', '-m', 'quadcopter.fit.validate', *sys.argv[1:]])}`."
        ),
        "",
        "## Inputs",
        "",
        *table("Source", "SHA-256"),
        row("TEST data card", digest(args.data / "data_card.json")),
        *(row(name, digest(args.data / name)) for name, _ in replays),
        row(args.plant.name, digest(args.plant)),
        row(args.estimate.name, digest(args.estimate)),
        row("MLP #2 torch", digest(args.mlp2)),
        row("MLP #2 cfsim", digest(args.cfsim_mlp2)),
        row("MLP #1 torch", digest(args.mlp1)),
        row("MLP #1 cfsim", digest(args.cfsim_mlp1)),
        *(
            row(name, digest(ROOT / "quadcopter" / name))
            for name in (
                "fitted.py",
                "plant.py",
                "estimate.py",
                "mlp.py",
                "fit/validate.py",
                "fit/gen_cfsim.py",
                "fit/fit_plant.py",
            )
        ),
    ]
    if baseline is None:
        lines += ["", "V2e is OPEN because the J5 ARX checkpoint was unavailable."]
    else:
        lines += [
            row(args.arx.name, baseline_hash),
            "",
            (
                f"V2e uses J5 ARX order {tuple(baseline['order'])}, fitted on MLP #2. V2a uses its direct estimate. "
                "V2b uses a conditional-mean truth proxy inverting Flow scale, yaw drift and expected bias. "
                "The proxy treats vertical estimate as truth. V2c uses "
                "the ARX position directly under ideal telemetry. The MLP #1 tables use the same ARX weights."
            ),
        ]
    return lines


def limitations(plant, cuda_measured):
    lines = [
        "",
        "## Interpretation and open work",
        "",
        (
            "- The reduced plant and cfsim use different contact rules. cfsim allows gentle landings "
            "and models walls and a ceiling. The plant's contact rule is a floor event at z ≤ 0. "
            "Compare status again with shared room boundaries and floor contact criteria."
        ),
        (
            "- The cfsim loop has a 1 kHz plant, the firmware attitude and rate controllers, and rotor reactions. "
            "The fitted loop uses a 100 Hz response with a lumped attitude and collective model. A matched "
            "warm start and matched-action rollouts would isolate the contribution of plant dynamics to V2c."
        ),
        (
            "- Battery, Flow, gyro and physical rows match where the model exposes the parameters. The "
            "stochastic trajectories differ in packet timing and noise realizations. A shared draft trajectory "
            "and link schedule would let a rerun separate those effects from the fitted dynamics."
        ),
    ]
    if not plant.drafts_enabled:
        lines += ["- Drafts are off in this checkpoint. cfsim's default condition includes them."]
    lines += [
        (
            "- The ARX position-only baseline needs a separately calibrated residual process to predict "
            "stochastic truth–estimate separation, including its upper tail."
        ),
        (
            "- A plant-level active mask would let the adapter pause batched lanes through the plant's "
            "public interface, including delay and draft state."
        ),
        "- Real-flight validation and refitting of the estimate distribution remain OPEN under V3.",
    ]
    if not cuda_measured:
        lines += ["- V4 CUDA throughput remains OPEN. This host measured the quad on CPU and MPS."]
    return lines


def main():
    defaults = QuadConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--plant", type=Path, default=defaults.plant)
    parser.add_argument("--estimate", type=Path, default=defaults.estimate)
    parser.add_argument("--estimate-entry", default=defaults.estimate_entry)
    parser.add_argument("--arx", type=Path, default=ARX_PATH)
    parser.add_argument("--mlp2", type=Path, default=defaults.mlp)
    parser.add_argument("--mlp1", type=Path, default=MODELS / "mlp1.mlp.pt")
    parser.add_argument("--cfsim-mlp2", type=Path, default=MODEL_FILE)
    parser.add_argument("--cfsim-mlp1", type=Path, default=MODEL_FILE.parents[1] / "fly/student.npz")
    parser.add_argument("--device", default="cpu", help="torch device for matched rollouts")
    parser.add_argument("--bench-devices", nargs="+", default=None, help="devices for the quad-only benchmark")
    parser.add_argument("--threads", type=int, default=4)  # OPEN: repeatable host benchmark setting.
    parser.add_argument("--bench-intervals", type=int, default=20)  # OPEN: measurement sample length.
    parser.add_argument("--report", type=Path, default=ROOT / "quadcopter/reports/v1.md")
    args = parser.parse_args()
    if min(args.threads, args.bench_intervals) < 1:
        parser.error("threads and bench intervals must be positive")
    torch.set_num_threads(args.threads)
    devices = args.bench_devices
    if devices is None:
        devices = ["cpu"]
        if torch.backends.mps.is_available():
            devices.append("mps")
        if torch.cuda.is_available():
            devices.append("cuda")

    card = json.loads((args.data / "data_card.json").read_text())
    if card["schema_version"] != 1 or card["env"]["cmd_hz"] != CMD_HZ:
        raise ValueError("expected the J2 cfsim v1 data card at 100 Hz")
    replays = []
    for item in card["splits"]["test"]["shards"]:
        name = item["file"]
        replay = read_replay(args.data / name)
        if replay["target"].shape[0] < TICKS:
            raise ValueError(f"{name} is shorter than 12 s")
        replay["target"] = replay["target"][:TICKS].copy()
        replays.append((name, replay))

    baseline = baseline_hash = None
    if args.arx.is_file():
        with args.arx.open("rb") as handle:
            baseline = torch.load(handle, map_location="cpu", weights_only=True)
            handle.seek(0)
            baseline_hash = file_digest(handle, "sha256").hexdigest()
    lines = report_intro(args, card, replays, baseline, baseline_hash)
    for label, mlp, source, scored in (
        ("MLP #2", args.mlp2, args.cfsim_mlp2, True),
        ("MLP #1 swap", args.mlp1, args.cfsim_mlp1, False),
    ):
        config = QuadConfig(mlp=mlp, plant=args.plant, estimate=args.estimate, estimate_entry=args.estimate_entry)
        manifest = FittedQuad(config, 1)
        if manifest.policy.source_sha256 != digest(source):
            raise ValueError(f"{label} torch checkpoint and cfsim source differ")
        print(f"{label}: {manifest.version}", flush=True)
        lines += ["", f"## {label}", ""]
        lines += validate(config, source, replays, baseline, args.device, scored=scored)
        lines += bench(config, devices, args.bench_intervals)
    cuda_measured = any(torch.device(device).type == "cuda" for device in devices)
    lines += limitations(PlantParams.load(args.plant), cuda_measured)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    result = "\n".join(lines) + "\n"
    args.report.write_text(result, encoding="utf-8")
    print(result, end="", flush=True)


if __name__ == "__main__":
    main()
