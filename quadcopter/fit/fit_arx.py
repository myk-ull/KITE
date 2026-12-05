"""Fit the 100 Hz option-A estimate-position baseline on cfsim fit/val shards."""

from __future__ import annotations

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch
from numba import njit
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
DT = 0.01  # docs/plan-sim.md §5, MLP #2 command period.
KP = 2.0  # external/cfsim/runtime/expert.py FIRMWARE_GAINS.pos_kp.
LIMIT = 1.1  # external/cfsim/runtime/expert.py TrackingExpert's per-axis velocity clamp.
SCORE_INTERVAL = (2.0, 12.0)  # external/cfsim/plan-track.md T2 tracking metric.
# OPEN: identification choices, selected by recursive estimate-position RMSE on val.
ORDERS = ((1, 1), (2, 2), (4, 4))
FIT_WINDOW_S = 2.0  # J5's 2 s rollout horizon, also used for ARX output-error fitting.
OPTIMIZER_ITERATIONS = 40  # OPEN: numerical work budget per order and axis.
# OPEN: tiny shrinkage toward the one-step fit to resolve nearly redundant input taps.
REFINEMENT_PENALTY = 1e-6


def sha256(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_card(directory):
    path = directory / "data_card.json"
    card = json.loads(path.read_text())
    if card["schema_version"] != 1 or card["env"]["cmd_hz"] != round(1 / DT):
        raise ValueError("Expected the cfsim schema v1 at 100 Hz")
    return path, card


def shard_paths(directory, card, split):
    if split not in ("fit", "val"):
        raise ValueError("This fitter accepts fit and val only")
    return [directory / shard["file"] for shard in card["splits"][split]["shards"]]


def atomic_save(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(model, temporary)
    temporary.replace(path)


@njit
def _drive(target_pos, target_vel, initial_position, initial_velocity, coef, p, dt, kp, limit, actual, gradient):
    """Single-axis recursive rollout and, optionally, the output-error Jacobian product."""
    ticks, episodes = target_pos.shape
    q = coef.size - p
    position = initial_position.copy()
    velocity = np.repeat(initial_velocity, p).reshape(episodes, p)
    drive = np.empty((episodes, q))
    for i in range(episodes):
        raw = kp * (target_pos[0, i] - position[i]) + target_vel[0, i]
        drive[i, :] = min(max(raw, -limit), limit)

    prediction = np.empty((ticks, episodes))
    prediction[0] = position
    if gradient:
        dpos = np.zeros((episodes, coef.size))
        dvel = np.zeros((episodes, p, coef.size))
        ddrive = np.zeros((episodes, q, coef.size))
        dv = np.empty(coef.size)
    loss = 0.0
    dloss = np.zeros(coef.size)
    for t in range(ticks - 1):
        for i in range(episodes):
            raw = kp * (target_pos[t, i] - position[i]) + target_vel[t, i]
            for lag in range(q - 1, 0, -1):
                drive[i, lag] = drive[i, lag - 1]
                if gradient:
                    ddrive[i, lag] = ddrive[i, lag - 1]
            drive[i, 0] = min(max(raw, -limit), limit)
            if gradient:
                for j in range(coef.size):
                    ddrive[i, 0, j] = -kp * dpos[i, j] if abs(raw) < limit else 0.0
            next_vel = 0.0
            for lag in range(p):
                next_vel += coef[lag] * velocity[i, lag]
            for lag in range(q):
                next_vel += coef[p + lag] * drive[i, lag]
            position[i] += dt * next_vel
            prediction[t + 1, i] = position[i]
            if gradient:
                e = position[i] - actual[t + 1, i]
                loss += e * e
                for j in range(coef.size):
                    dv[j] = velocity[i, j] if j < p else drive[i, j - p]
                    for lag in range(p):
                        dv[j] += coef[lag] * dvel[i, lag, j]
                    for lag in range(q):
                        dv[j] += coef[p + lag] * ddrive[i, lag, j]
                    dpos[i, j] += dt * dv[j]
                    dloss[j] += 2 * e * dpos[i, j]
            for lag in range(p - 1, 0, -1):
                velocity[i, lag] = velocity[i, lag - 1]
                if gradient:
                    dvel[i, lag] = dvel[i, lag - 1]
            velocity[i, 0] = next_vel
            if gradient:
                dvel[i, 0] = dv
    count = (ticks - 1) * episodes
    return prediction, loss / count, dloss / count


def rollout(target, initial_position, model, *, initial_velocity=None):
    """Predict estimate position (T,N,3) from takeoff-frame targets (T,N,6).

    Only row zero of the estimate seeds the default rollout. The position at row t+1
    responds to targets through row t. Accepts numpy arrays or CPU tensors.
    """
    target = np.asarray(target, dtype=np.float64)
    position = np.asarray(initial_position, dtype=np.float64)
    if target.ndim != 3 or target.shape[2] != 6 or target.shape[0] == 0:
        raise ValueError("Expected a nonempty target stream of shape (T, N, 6)")
    if position.shape != (target.shape[1], 3):
        raise ValueError("Expected initial_position of shape (N, 3)")
    if target.shape[0] == 1:
        return position[None].copy()
    velocity = np.zeros_like(position) if initial_velocity is None else np.asarray(initial_velocity, dtype=np.float64)
    coef = np.asarray(model["coefficients"], dtype=np.float64)
    return np.stack([
        _drive(
            target[:, :, axis], target[:, :, axis + 3], position[:, axis], velocity[:, axis],
            coef[axis], model["order"][0], model["dt_s"], model["position_kp"], model["speed_limit_m_s"],
            target[:0, :, axis], False,
        )[0]
        for axis in range(3)
    ], axis=-1)


def initial_fit(shards, p, q):
    """Accumulate the normal equations serially by shard instead of storing the full design."""
    gram = np.zeros((3, p + q, p + q))
    cross = np.zeros((3, p + q))
    first = max(p, q - 1)
    for path in shards:
        with np.load(path, allow_pickle=False) as data:
            position = data["log"][:, :, :3].astype(np.float64)
            target = data["target"]
            valid = data["valid"]
        delta = np.diff(position, axis=0) / DT
        drive = np.clip(KP * (target[:, :, :3] - position) + target[:, :, 3:], -LIMIT, LIMIT)
        last = delta.shape[0]
        live = valid[first + 1:last + 1]
        for axis in range(3):
            regressors = [delta[first - j - 1:last - j - 1, :, axis][live] for j in range(p)]
            regressors += [drive[first - j:last - j, :, axis][live] for j in range(q)]
            x = np.column_stack(regressors)
            y = delta[first:last, :, axis][live]
            gram[axis] += x.T @ x
            cross[axis] += x.T @ y
    return np.stack([np.linalg.lstsq(g, c, rcond=None)[0] for g, c in zip(gram, cross)])


def fit_windows(shards):
    """Use the first complete horizon in every fit episode for output-error refinement."""
    horizon = round(FIT_WINDOW_S / DT)
    target, position = [], []
    for path in shards:
        with np.load(path, allow_pickle=False) as data:
            live = data["valid_steps"] > horizon
            target.append(data["target"][:horizon + 1, live])
            position.append(data["log"][:horizon + 1, live, :3])
    return np.concatenate(target, axis=1).astype(np.float64), np.concatenate(position, axis=1).astype(np.float64)


def output_error(coef, initial, p, target_pos, target_vel, actual, initial_velocity):
    _, mse, jac = _drive(
        target_pos, target_vel, actual[0], initial_velocity, coef, p, DT, KP, LIMIT, actual, True,
    )
    if not np.isfinite(mse) or not np.isfinite(jac).all():
        return np.inf, np.zeros_like(coef)
    delta = coef - initial
    return mse + REFINEMENT_PENALTY * (delta @ delta), jac + 2 * REFINEMENT_PENALTY * delta


def refine(model, target, actual):
    p, _ = model["order"]
    result = model["coefficients"].copy()
    for axis, initial in enumerate(model["coefficients"]):
        target_pos = np.ascontiguousarray(target[:, :, axis])
        target_vel = np.ascontiguousarray(target[:, :, axis + 3])
        position = np.ascontiguousarray(actual[:, :, axis])
        args = (initial, p, target_pos, target_vel, position, np.zeros_like(position[0]))
        fitted = minimize(output_error, initial, args=args, jac=True, method="L-BFGS-B",
                          options={"maxiter": OPTIMIZER_ITERATIONS})
        if np.isfinite(fitted.fun) and fitted.fun <= output_error(initial, *args)[0]:
            result[axis] = fitted.x
    return {**model, "coefficients": result}


def validation(paths, model):
    errors = {}
    sums = np.zeros(3)
    ticks = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            time = data["t"]
            target = data["target"]
            actual = data["log"][:, :, :3]
            valid = data["valid"]
            streams = data["stream_type"]
            length = data["valid_steps"]
            endpoint_status = data["status"][length - 1, np.arange(length.size)]
        predicted = rollout(target, actual[0], model)
        delta = predicted - actual
        if not np.isfinite(delta[valid]).all():
            return None
        sums += (delta[valid] ** 2).sum(axis=0)
        ticks += int(valid.sum())
        score = (time >= SCORE_INTERVAL[0]) & (time <= SCORE_INTERVAL[1])
        # T2 is the mean of episode-wise mean Euclidean errors, among non-crashed episodes.
        for i in np.flatnonzero(endpoint_status == 0):
            kind = str(streams[i])
            sample = score & valid[:, i]
            if not sample.any():
                continue
            target_pos = target[sample, i, :3]
            errors.setdefault(kind, []).append((
                np.linalg.norm(predicted[sample, i] - target_pos, axis=-1).mean(),
                np.linalg.norm(actual[sample, i] - target_pos, axis=-1).mean(),
                np.sqrt((delta[sample, i] ** 2).mean(axis=0)),
            ))
    per_stream = {}
    for kind, rows in sorted(errors.items()):
        fitted, cfsim, axes = zip(*rows)
        per_stream[kind] = {
            "episodes": len(rows),
            "arx_mean_tracking_m": float(np.mean(fitted)),
            "cfsim_mean_tracking_m": float(np.mean(cfsim)),
            "mean_episode_position_rmse_xyz_m": np.mean(axes, axis=0).tolist(),
        }
    return {
        "position_rmse_xyz_m": np.sqrt(sums / ticks).tolist(),
        "position_rmse_m": float(np.sqrt(sums.sum() / (3 * ticks))),
        "valid_ticks": ticks,
        "tracking_interval_s": list(SCORE_INTERVAL),
        "streams": per_stream,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/quad/cfsim")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/quad/fit/arx_v1.pt")
    args = parser.parse_args()
    card_path, card = read_card(args.data)
    fit = shard_paths(args.data, card, "fit")
    val = shard_paths(args.data, card, "val")
    target, actual = fit_windows(fit)
    results = []
    for p, q in ORDERS:
        initial = {
            "format": 1, "order": [p, q], "dt_s": DT, "position_kp": KP, "speed_limit_m_s": LIMIT,
            "coefficients": initial_fit(fit, p, q),
        }
        refined = refine(initial, target, actual)
        # Use the on-disk float32 precision for candidate selection and the reported errors.
        for name, model in (("one-step", initial), ("output-error", refined)):
            model["coefficients"] = model["coefficients"].astype(np.float32)
            metrics = validation(val, model)
            print(f"ARX({p},{q}) {name} val position RMSE: "
                  f"{metrics['position_rmse_m']:.5f} m" if metrics else f"ARX({p},{q}) {name} diverged", flush=True)
            if metrics:
                results.append((metrics["position_rmse_m"], name, model, metrics))
    if not results:
        raise RuntimeError("No candidate produced finite validation trajectories")
    _, name, model, metrics = min(results, key=lambda item: item[0])
    source_files = {str(card_path.relative_to(args.data)): sha256(card_path), Path(__file__).name: sha256(__file__)}
    source_files.update({path.name: sha256(path) for path in fit + val})
    payload = {
        **model, "coefficients": torch.from_numpy(model["coefficients"]),
        "metadata": {
            "source_sha256": source_files,
            "made_by": "python -m quadcopter.fit.fit_arx",
            "fit": name,
            "equation": "u[t]=clip(kp*(target_pos[t]-y[t])+target_vel[t], ±limit); "
                        "v[t+1]=sum(a[j]*v[t-j])+sum(b[j]*u[t-j]); y[t+1]=y[t]+dt*v[t+1]",
            "initialization": "initial estimate position, zero velocity, steady initial saturated drive",
            "coefficients": "rows x/y/z; AR velocity taps first, then saturated-drive taps; newest first",
            "val_candidates": [{"order": m["order"], "fit": method, "position_rmse_m": score}
                               for score, method, m, _ in results],
            "validation": metrics,
        },
    }
    atomic_save(payload, args.out)
    print(f"Wrote {args.out}; selected ARX{tuple(model['order'])} {name}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
