"""Fit StubQuad's estimate-space lag using cfsim and the MLP #2 teacher.

Run with the cfsim venv and with the repo root and external/cfsim on PYTHONPATH:
    python -m quadcopter.fit.stub_tau
"""

import argparse

import numpy as np
from cfsim import CFEnv, state
from cfsim.core import init_state
from cfsim.track_task import MAX_TARGET_SPEED  # plan-track D2, 0.5 m/s.
from runtime.expert import TrackingExpert


CMD_HZ = 100  # MLP #2 training clock, external/cfsim/plan-track.md.
EPISODE_S = 12  # MLP #2 training horizon, external/cfsim/plan-track.md.
HOLD_S = 1.0  # Midpoint of the air-spawn hold, external/cfsim/docs/track.md.
HEIGHT_M = (0.3, 1.0)  # J1 brief and docs/plan-quad.md §2, above the takeoff plane.


def reset_air_at_fit_heights(env):
    """Keep CFEnv's random parameters, horizontal spawn, heading and radio/draft draws."""
    env.reset()
    params = env.params
    truth = env.truth()
    pos = truth["pos"]
    pos[:, 2] = params.z_rest + env.rng.uniform(*HEIGHT_M, size=env.n)
    # Reuse the same hover thrust and initialization as CFEnv._reset's air branch.
    env.S[:] = init_state(
        env.P, pos, rpy=truth["rpy"], motor_thrust=(params.mass * params.g / 4.0)[:, None],
        landed=np.zeros(env.n, dtype=bool), sp_thrust=np.floor(params.hover_thrust_u16(env.firmware)),
        flags=env.flags,
    )
    env.obs = state.view(env.S, "obs").copy()
    return env.obs


def make_targets(start, axes, dt):
    """Each lane varies one velocity axis with paired outward/return steps and ramps."""
    # The first leg can travel half the height band at D2 top speed, even when starting at either edge.
    midpoint = sum(HEIGHT_M) / 2
    leg_ticks = int((HEIGHT_M[1] - midpoint) / (MAX_TARGET_SPEED * dt))
    step = np.repeat([1.0, -1.0], leg_ticks)
    phase = np.arange(2 * leg_ticks)
    ramp = np.minimum(phase, 2 * leg_ticks - phase) / leg_ticks
    ramp = np.concatenate((ramp, -ramp))

    ticks, hold_ticks = round(EPISODE_S / dt), round(HOLD_S / dt)
    repeats = (ticks - hold_ticks) // (step.size + ramp.size)
    wave = np.concatenate((np.tile(step, repeats), np.tile(ramp, repeats)))
    velocity = np.zeros((ticks, start.shape[0], 3))
    direction = np.where(start[:, 2] <= midpoint, 1.0, -1.0)
    lanes = np.arange(start.shape[0])
    velocity[hold_ticks:hold_ticks + wave.size, lanes, axes] = (
        MAX_TARGET_SPEED * wave[:, None] * direction
    )
    position = np.broadcast_to(start, velocity.shape).copy()
    position[1:] += np.cumsum(velocity[:-1], axis=0) * dt
    return np.concatenate((position, velocity), axis=-1), hold_ticks


def collect(env, expert, axes):
    log = reset_air_at_fit_heights(env)
    targets, first = make_targets(log[:, :3], axes, env.dt_cmd)
    lanes = np.arange(env.n)
    obs_columns = 3 + axes
    command = np.empty((len(targets), env.n))
    measured = np.empty((len(targets) + 1, env.n))
    measured[0] = log[lanes, obs_columns]
    terminated = np.zeros(env.n, dtype=bool)
    expert.reset()
    for i, target in enumerate(targets):
        # Fit the stub's simplified law in the takeoff frame. The teacher still flies its full PID,
        # including its z integral and rotation into body yaw before clamping.
        setpoint = 2.0 * (target[:, :3] - log[:, :3]) + target[:, 3:]
        command[i] = np.clip(setpoint, -1.1, 1.1)[lanes, axes]  # plan-sim §7.3, 2026.08 velocity limits.
        log, _, term, _, _ = env.step(expert.act(log, target))
        measured[i + 1] = log[lanes, obs_columns]
        terminated |= term

    finite = np.isfinite(command).all(axis=0) & np.isfinite(measured).all(axis=0)
    keep = ~terminated & finite
    return command[first:, keep], measured[first:, keep], keep


def fit_lag(command, measured, dt):
    """Minimize rollout velocity error for each episode, using its first sample as v[0]."""
    def mse(alpha):
        prediction = measured[0].copy()
        error = np.zeros_like(prediction)
        for setpoint, observation in zip(command, measured[1:], strict=True):
            prediction += alpha * (setpoint - prediction)
            error += (prediction - observation) ** 2
        return error / len(command)

    # alpha = 1 - exp(-dt / tau) lies between instantaneous response and no response.
    lo = np.zeros(command.shape[1])
    hi = np.ones_like(lo)
    # Numerical search tolerance on alpha; this resolves the reported lag to milliseconds.
    while np.max(hi - lo) > 1e-6:
        third = (hi - lo) / 3
        left, right = lo + third, hi - third
        prefer_left = mse(left) <= mse(right)
        lo = np.where(prefer_left, lo, left)
        hi = np.where(prefer_left, right, hi)
    alpha = (lo + hi) / 2
    return -dt / np.log1p(-alpha), np.sqrt(mse(alpha))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="CFEnv random seed")
    parser.add_argument("--episodes-per-axis", type=int, default=64, help="calibration sample size per axis")
    args = parser.parse_args()
    if args.seed < 0 or args.episodes_per_axis < 1:
        parser.error("seed must be nonnegative and episode count must be positive")

    axes = np.repeat(np.arange(3), args.episodes_per_axis)
    # MLP #2 training settings (external/cfsim/plan-track.md), with J1's air-only start and fit targets.
    env = CFEnv(
        len(axes), seed=args.seed, cmd_hz=CMD_HZ, firmware="2026.08", drones_per_world=1,
        drones_on_dongle=2, extras="default", randomize=True, spawn="air", spawn_yaw="random",
        auto_reset=False, max_time_s=EPISODE_S,
    )
    expert = TrackingExpert(env.n, hz=env.cmd_hz, firmware=env.firmware)
    print(f"TrackingExpert in CFEnv {env.firmware}, {env.cmd_hz} Hz, {env.drones_on_dongle} drones per dongle, "
          f"randomized default extras, air spawn {HEIGHT_M} m, seed {args.seed}", flush=True)
    print(f"{env.n} episodes of {EPISODE_S} s, target-velocity steps and ramps up to {MAX_TARGET_SPEED} m/s",
          flush=True)
    command, measured, keep = collect(env, expert, axes)
    print(f"Fit uses delayed stateEstimate telemetry; kept {keep.sum()}/{env.n} complete finite episodes.")
    if np.unique(axes[keep]).size != 3:
        raise RuntimeError("need completed episodes on all three axes")
    tau, rmse = fit_lag(command, measured, env.dt_cmd)
    axis = axes[keep]
    for name, mask in (("x", axis == 0), ("y", axis == 1), ("x/y", axis < 2), ("z", axis == 2)):
        lo, median, hi = np.percentile(tau[mask], [10, 50, 90])
        print(f"{name}: n={mask.sum()}, tau_v median={median:.4f} s, p10–p90={lo:.4f}–{hi:.4f} s, "
              f"median velocity RMSE={np.median(rmse[mask]):.4f} m/s")


if __name__ == "__main__":
    main()
