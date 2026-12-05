"""Flow-deck telemetry at 100 Hz in the takeoff frame and cflib log units."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import expm1
from pathlib import Path

import torch

from .model import EpisodeRandom
from .plant import _COLLECTIVE_N_PER_U16, DT, PlantState, _decode_thrust, _ou_coefficients, _TickRandom, _wrap_pi

DEFAULT_ESTIMATE_PATH = Path(__file__).with_name("models") / "cfsim_prior.estimate.json"

# cfsim/core.py EST_EVERY × DT and estimator.py TOF_EVERY × core.DT, in ms.
_EST_MS = 10
_TOF_MS = 25
_TOF_GAIN = -expm1(-DT / 0.02)  # cfsim estimator.TOF_TAU = 20 ms.
_TOF_MAX_M = 4.0  # cfsim estimator.TOF_MAX, VL53L1x range in research.md §4.1.


@dataclass(frozen=True)
class EstimateParams:
    """An estimate-model file and the selected distribution of effective Flow velocity scale."""

    distributions: dict
    scale_priors: dict
    scale_prior: str
    ocv_v: tuple[float, ...]
    metadata: dict

    @classmethod
    def load(cls, path=DEFAULT_ESTIMATE_PATH, *, scale_prior: str | None = None) -> EstimateParams:
        with Path(path).open(encoding="utf-8") as handle:
            model = json.load(handle)
        if model["format"] != 1:
            raise ValueError(f"unsupported estimate format {model['format']}")
        priors = model["scale_priors"]
        name = model["default_scale_prior"] if scale_prior is None else scale_prior
        if name not in priors:
            raise ValueError(f"unknown Flow scale prior {name!r}; available: {', '.join(priors)}")
        return cls(model["distributions"], priors, name, tuple(model["battery_ocv_v"]), model["metadata"])

    @property
    def _specs(self) -> dict:
        return {**self.distributions, "flow_scale": self.scale_priors[self.scale_prior]}

    def nominal(self, n: int, device) -> dict[str, torch.Tensor]:
        return {
            name: torch.full((n,), spec["nominal"], dtype=torch.float32, device=device)
            for name, spec in self._specs.items()
        }

    def sample(self, rng: EpisodeRandom, n: int, device) -> dict[str, torch.Tensor]:
        """Draw a float32 parameter tensor for each distribution in the JSON."""
        specs = self._specs
        uses_uniform = ("uniform", "multiply_uniform", "reciprocal_uniform")
        n_uniform = sum(spec["kind"] in uses_uniform for spec in specs.values())
        n_normal = sum(spec["kind"] == "clipped_normal" for spec in specs.values())
        uniform = iter(rng.uniform(n_uniform).to(device=device, dtype=torch.float32).unbind(-1)) if n_uniform else iter(())
        normal = iter(rng.normal(n_normal).to(device=device, dtype=torch.float32).unbind(-1)) if n_normal else iter(())
        draws = {}
        for name, spec in specs.items():
            kind, nominal = spec["kind"], spec["nominal"]
            if kind == "fixed":
                draw = torch.full((n,), nominal, dtype=torch.float32, device=device)
            elif kind == "clipped_normal":
                clip = spec["clip"]
                draw = nominal + (spec["sigma"] * next(normal)).clamp(-clip, clip)
            elif kind in uses_uniform:
                lo, hi = spec["lo"], spec["hi"]
                draw = lo + (hi - lo) * next(uniform)
                if kind == "multiply_uniform":
                    draw = nominal * draw
                elif kind == "reciprocal_uniform":
                    draw = spec["numerator"] / draw
            else:
                raise ValueError(f"unknown distribution for {name}: {kind!r}")
            draws[name] = draw
        return draws


def _in_takeoff_xy(xy: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    x, y = xy.unbind(dim=1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c * x + s * y, -s * x + c * y), dim=1)


class EstimateModel:
    """Takeoff-frame Flow-deck error model with a one-tick telemetry buffer.

    Read `log` for the sample currently available to the policy. `takeoff_pos`
    and `takeoff_yaw` describe the fixed frame used for room conversion.
    """

    def __init__(self, n: int, device, params: EstimateParams | None = None, *, perfect_voltage=None):
        self.params = EstimateParams.load() if params is None else params
        self.n = n
        self.device = torch.device(device)
        self.perfect_voltage = perfect_voltage
        self.episode_params = self.params.nominal(n, self.device)
        self.log = torch.zeros((n, 13), dtype=torch.float32, device=self.device)
        self._pending = self.log
        self.takeoff_pos = torch.zeros_like(self.log[:, :3])
        self.takeoff_yaw = torch.zeros_like(self.log[:, 0])
        self._yaw_error = torch.zeros_like(self.takeoff_yaw)
        self._vel_noise = torch.zeros_like(self.takeoff_pos)
        self._vel_bias = torch.zeros_like(self.log[:, :2])
        self._att_noise = torch.zeros_like(self.takeoff_pos)
        self._tof_z = torch.zeros_like(self.takeoff_yaw)
        self._tof_phase_ms = torch.zeros(n, dtype=torch.int64, device=self.device)
        self._soc = self.episode_params["soc0"]
        self._ocv = self.log.new_tensor(self.params.ocv_v)
        self._noise = _TickRandom(n, self.device, 12)  # Velocity 3, bias 2, ToF 1, attitude 3, gyro 3.
        self._cache_coefficients()

    @property
    def telemetry_delay_s(self) -> float:
        """Age added by the one-tick buffer, which perfect mode bypasses."""
        return DT if self.perfect_voltage is None else 0.0

    def _cache_coefficients(self) -> None:
        p = self.episode_params
        decay, gain = _ou_coefficients(p["est_vel_tau"])
        self._vel_decay = decay[:, None]
        self._vel_gain_xy = (gain * p["est_vel_sigma"])[:, None]
        self._vel_gain_z = (gain * p["est_vz_sigma"])[:, None]
        decay, gain = _ou_coefficients(p["est_vel_bias_tau"])
        self._bias_decay = decay[:, None]
        self._bias_gain = (gain * p["est_vel_bias_sigma"])[:, None]
        decay, gain = _ou_coefficients(p["est_att_tau"])
        self._att_decay = decay[:, None]
        self._att_gain = (gain * p["est_att_sigma"])[:, None]
        zero = torch.zeros_like(decay)
        self._att_bias = torch.stack((p["est_roll_bias"], p["est_pitch_bias"], zero), dim=1)
        self._gyro_bias = torch.stack((p["gyro_bias_x"], p["gyro_bias_y"], p["gyro_bias_z"]), dim=1)
        # cfsim params.py and research.md §9: nominal 0.25 deg/s white input, ~0.1 deg/s after the 80 Hz LPF.
        # At the telemetry rate use the smooth plant rates plus the attenuated gyro noise.
        self._gyro_sigma = (0.4 * p["gyro_noise"])[:, None]
        self._charge_scale = DT / (3600.0 * p["bat_cap_ah"])  # A·s to Ah, cfsim battery.battery_step.

    def _terminal_voltage(self, thrust: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Loaded terminal voltage and motor power from cfsim's 1S equivalent circuit."""
        p = self.episode_params
        # Uniform 0–100% state-of-charge knots from cfsim battery.OCV_SOC.
        segments = self._ocv.numel() - 1
        idx = self._soc.clamp(0.0, 1.0) * segments
        low = idx.to(torch.int64).clamp_max(segments - 1)
        left = self._ocv[low]
        ocv = left + (idx - low) * (self._ocv[low + 1] - left) + p["bat_ocv_offset"]
        power = p["bat_kp"] * thrust
        base = ocv - p["bat_r_int"] * p["bat_i_idle"]
        disc = base.square() - 4.0 * p["bat_r_int"] * power
        # cfsim uses the larger quadratic root, or base/2 in overload.
        positive = disc > 0.0
        root = torch.where(positive, torch.where(positive, disc, 1.0).sqrt(), 0.0)
        return 0.5 * (base + root), power

    def reset(self, mask, truth_pos, truth_yaw, rng: EpisodeRandom, *, truth_vel=None, thrust=None,
              takeoff_pos=None, overrides=None) -> torch.Tensor:
        """Reset selected lanes and return the initial log, priming the telemetry delay.

        Like a cfsim air spawn, the takeoff x/y is under the spawn and z=0 is
        at the landed ToF reference by default. A supplied origin changes the
        reported coordinates while preserving the physical ToF height.
        """
        mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool).reshape(self.n)
        rows = mask[:, None]
        pos = torch.as_tensor(truth_pos, device=self.device, dtype=torch.float32).reshape(self.n, 3)
        yaw = torch.as_tensor(truth_yaw, device=self.device, dtype=torch.float32).reshape(self.n)
        if self.perfect_voltage is None:
            drawn = self.params.sample(rng, self.n, self.device)
        else:
            drawn = self.params.nominal(self.n, self.device)
        if overrides:
            drawn.update(overrides)
        p = {name: torch.where(mask, draw, self.episode_params[name]) for name, draw in drawn.items()}
        self.episode_params = p
        self._cache_coefficients()
        if self.perfect_voltage is None:
            self._noise.reset(mask, rng)
            start_xy = rng.normal(2).to(pos) * p["start_est_sigma"][:, None]
        else:
            start_xy = torch.zeros_like(pos[:, :2])

        # cfsim core.init_state and est_perfect: z is height above the landed reference.
        if takeoff_pos is None:
            takeoff_pos = torch.cat((pos[:, :2], p["z_rest"][:, None]), dim=1)
        self.takeoff_pos = torch.where(rows, takeoff_pos, self.takeoff_pos)
        self.takeoff_yaw = torch.where(mask, yaw, self.takeoff_yaw)
        height = pos[:, 2] - p["z_rest"]
        offset = pos - takeoff_pos
        log_pos = torch.cat((_in_takeoff_xy(offset[:, :2], yaw) + start_xy, offset[:, 2:]), dim=1)
        log_vel = torch.zeros_like(pos)
        if truth_vel is not None:
            vel = torch.as_tensor(truth_vel, device=self.device, dtype=torch.float32).reshape_as(pos)
            log_vel = torch.cat((_in_takeoff_xy(vel[:, :2], yaw), vel[:, 2:]), dim=1)

        self._yaw_error = torch.where(mask, 0.0, self._yaw_error)
        self._vel_noise = torch.where(rows, 0.0, self._vel_noise)
        self._vel_bias = torch.where(rows, torch.stack((p["est_vel_bias_x0"], p["est_vel_bias_y0"]), dim=1)
                                     * p["est_vel_bias_sigma"][:, None], self._vel_bias)
        self._att_noise = torch.where(rows, 0.0, self._att_noise)
        self._tof_z = torch.where(mask, height, self._tof_z)
        self._tof_phase_ms = torch.where(mask, 0, self._tof_phase_ms)
        self._soc = torch.where(mask, p["soc0"], self._soc)
        initial_thrust = torch.zeros_like(height)
        if thrust is not None:
            initial_thrust = torch.as_tensor(thrust, device=self.device, dtype=torch.float32).reshape_as(height)
        if self.perfect_voltage is None:
            voltage, _ = self._terminal_voltage(initial_thrust)
        else:
            voltage = torch.full_like(height, self.perfect_voltage)
        initial = torch.cat((log_pos, log_vel, torch.zeros_like(self.log[:, 6:12]), voltage[:, None]), dim=1)
        self.log = torch.where(rows, initial, self.log)
        self._pending = torch.where(rows, initial, self._pending)
        return self.log

    def step(self, plant_state: PlantState, thrust_cmd: torch.Tensor, *, active=None) -> torch.Tensor:
        """Deliver the previous 100 Hz sample, or current truth in perfect mode."""
        if self.perfect_voltage is not None:
            pos = plant_state.pos - self.takeoff_pos
            vel = plant_state.vel
            rpy = plant_state.rpy
            yaw = _wrap_pi(rpy[:, 2] - self.takeoff_yaw)
            angles = torch.stack((rpy[:, 0], -rpy[:, 1], yaw), dim=1).rad2deg()
            sample = torch.cat((_in_takeoff_xy(pos[:, :2], self.takeoff_yaw), pos[:, 2:],
                                _in_takeoff_xy(vel[:, :2], self.takeoff_yaw), vel[:, 2:], angles,
                                plant_state.omega.rad2deg(), torch.full_like(yaw[:, None], self.perfect_voltage)), dim=1)
            self.log = sample if active is None else torch.where(active[:, None], sample, self.log)
            return self.log

        rows = None if active is None else active[:, None]

        def advance(previous, value):
            if active is None:
                return value
            return torch.where(active if previous.ndim == 1 else rows, value, previous)

        p = self.episode_params
        height = plant_state.pos[:, 2] - p["z_rest"]
        self._yaw_error = advance(self._yaw_error, self._yaw_error + p["est_yaw_drift"] * DT)
        noise = self._noise.normal(active)

        # cfsim est_update velocity noise and slow bias. 0.5 m is the reference
        # height for the Flow angular-rate measurement (research.md §4.4).
        hm = (height / 0.5).clamp_min(1.0)[:, None]
        velocity_noise = torch.cat((hm * self._vel_gain_xy * noise[:, :2],
                                    self._vel_gain_z * noise[:, 2:3]), dim=1)
        self._vel_noise = advance(self._vel_noise, self._vel_decay * self._vel_noise + velocity_noise)
        self._vel_bias = advance(self._vel_bias, self._bias_decay * self._vel_bias + self._bias_gain * noise[:, 3:5])
        angle = self.takeoff_yaw + self._yaw_error
        vel_xy = _in_takeoff_xy(plant_state.vel[:, :2] * p["flow_scale"][:, None], angle)
        vel_xy = vel_xy + self._vel_noise[:, :2] + hm * self._vel_bias
        vel_z = plant_state.vel[:, 2:] + self._vel_noise[:, 2:]
        pos_xy = self._pending[:, :2] + DT * vel_xy

        # Match cfsim core.py: sample on the 100 Hz update that contains a 40 Hz ToF tick.
        self._tof_phase_ms = advance(self._tof_phase_ms, (self._tof_phase_ms + _EST_MS).remainder(_TOF_MS))
        sample_tof = (self._tof_phase_ms < _EST_MS) & (height < _TOF_MAX_M)
        if active is not None:
            sample_tof = sample_tof & active
        distance = torch.where(sample_tof, height, 0.0).clamp_min(0.0)  # Nonnegative distance on a valid sample.
        # cfsim estimator.py, firmware zranger2.c (research.md §4.2), with cfsim's 3 mm noise floor.
        sigma = (0.0025 * (1.0 + (2.921 * (distance - 2.5)).exp()) * p["est_tof_scale"]).clamp_min(0.003)
        self._tof_z = torch.where(sample_tof, distance + sigma * noise[:, 5], self._tof_z)
        tof_local = self._tof_z - (self.takeoff_pos[:, 2] - p["z_rest"])
        pos_z = self._pending[:, 2] + _TOF_GAIN * (tof_local - self._pending[:, 2])

        self._att_noise = advance(self._att_noise, self._att_decay * self._att_noise + self._att_gain * noise[:, 6:9])
        rpy = plant_state.rpy + self._att_bias + self._att_noise
        yaw = _wrap_pi(rpy[:, 2] - self.takeoff_yaw + self._yaw_error)
        # state.OBS_FIELDS uses legacy pitch, nose up positive, and gyro in body deg/s.
        attitude = torch.stack((rpy[:, 0], -rpy[:, 1], yaw), dim=1).rad2deg()
        gyro = plant_state.omega.rad2deg() + self._gyro_bias + self._gyro_sigma * noise[:, 9:12]

        thrust = plant_state.thrust
        if thrust is None:
            # Logged truth can omit the rotor state. Use the compensated command map in that case.
            thrust = _decode_thrust(thrust_cmd.to(self._soc).reshape_as(self._soc)) * _COLLECTIVE_N_PER_U16
        voltage, power = self._terminal_voltage(thrust)
        current = p["bat_i_idle"] + power / voltage.clamp_min(0.5)  # cfsim battery.battery_step current denominator.
        # Physical empty-pack bound.
        self._soc = advance(self._soc, (self._soc - current * self._charge_scale).clamp_min(0.0))

        self.log = advance(self.log, self._pending)
        sample = torch.cat((pos_xy, pos_z[:, None], vel_xy, vel_z, attitude, gyro, voltage[:, None]), dim=1)
        self._pending = advance(self._pending, sample)
        return self.log
