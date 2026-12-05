"""Batched Torch port of the cfsim MLP policy observation and action pipeline."""

from __future__ import annotations

import math

import torch

# Observation layouts and previous-action units in external/cfsim/runtime/obs.py.
_OBS_DIMS = {1: 19, 2: 23, 3: 26}
_PREV_ACTION_SCALE = (20.0, 20.0, 90.0, 22500.0)
_PREV_ACTION_OFFSET = (0.0, 0.0, 0.0, 37500.0)
_BATTERY_REFERENCE = 3.8
_D2R = math.pi / 180.0
_ACTIVATIONS = {"tanh": torch.tanh, "relu": torch.relu}


class _PID:
    """Three-axis pid.c recurrence, as ported in external/cfsim/runtime/expert.py."""

    def __init__(self, n, axis_loop, expert, device, dtype):
        g = expert["gains"]
        self.kp, self.ki, self.kd, self.kff = (
            torch.as_tensor(g[f"{axis_loop}_{term}"], device=device, dtype=dtype)
            for term in ("kp", "ki", "kd", "kff")
        )
        integral_limit = g[f"{axis_loop}_i_limit"]
        if integral_limit is None:
            integral_limit = g["i_limit"]
        self.i_limit = torch.as_tensor(integral_limit, device=device, dtype=dtype)
        self.dt = expert["dt"]
        self.coeffs = expert["filter_coeffs"] if g["d_filter"] else None
        self.integ = torch.zeros((n, 3), device=device, dtype=dtype)
        self.prev = torch.zeros_like(self.integ)
        self.d1 = torch.zeros_like(self.integ)
        self.d2 = torch.zeros_like(self.integ)

    def reset(self, mask):
        self.integ.masked_fill_(mask, 0.0)
        self.d1.masked_fill_(mask, 0.0)
        self.d2.masked_fill_(mask, 0.0)

    def update(self, desired, measured, out_limit, active=None):
        error = desired - measured
        derivative = -(measured - self.prev) / self.dt
        if self.coeffs is not None:
            # Crazyflie firmware filter.c lpf2pApply, with the delay state per axis.
            b0, b1, b2, a1, a2 = self.coeffs
            d0 = derivative - self.d1 * a1 - self.d2 * a2
            d0 = torch.where(torch.isfinite(d0), d0, derivative)
            derivative = d0 * b0 + self.d1 * b1 + self.d2 * b2
            if active is None:
                self.d2, self.d1 = self.d1, d0
            else:
                self.d2 = torch.where(active, self.d1, self.d2)
                self.d1 = torch.where(active, d0, self.d1)
        derivative = torch.where(torch.isnan(derivative), 0.0, derivative)
        integral = self.integ + error * self.dt
        # pid.c: a zero limit disables the integral clamp and nonpositive output
        # limits disable the output clamp in the reference expert.
        integral = torch.where(
            self.i_limit != 0, integral.clamp(-self.i_limit, self.i_limit), integral
        )
        self.integ = integral if active is None else torch.where(active, integral, self.integ)
        out = self.kp * error + self.kd * derivative
        out = out + self.ki * integral + self.kff * desired
        if out_limit is not None:
            out = torch.where(out_limit > 0, out.clamp(-out_limit, out_limit), out)
        self.prev = measured if active is None else torch.where(active, measured, self.prev)
        return out


def _body_yaw(vector, cos_yaw, sin_yaw):
    x, y, z = vector.unbind(-1)
    return torch.stack((x * cos_yaw + y * sin_yaw, -x * sin_yaw + y * cos_yaw, z), dim=-1)


class _ShadowExpert:
    """PositionExpert (v2) or TrackingExpert (v3), with checkpoint-resolved gains."""

    def __init__(self, n, expert, device, dtype):
        self.g = expert["gains"]
        _, self.max_thrust = expert["rpyt_limits"]
        self.pid_pos = _PID(n, "pos", expert, device, dtype)
        self.pid_vel = _PID(n, "vel", expert, device, dtype)
        self.lim_pos = expert["pos_limit"].to(device=device, dtype=dtype)
        self.lim_vel = expert["vel_limit"].to(device=device, dtype=dtype)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)

    def reset(self, mask):
        self.fresh.logical_or_(mask)
        self.pid_pos.reset(mask[:, None])
        self.pid_vel.reset(mask[:, None])

    def act(self, log, target_pos, target_vel, cos_yaw, sin_yaw, active=None):
        position, velocity = log[:, :3], log[:, 3:6]
        pos_body = _body_yaw(position, cos_yaw, sin_yaw)
        vel_body = _body_yaw(velocity, cos_yaw, sin_yaw)
        # positionControllerResetAllPID: use the measured position and zero velocity.
        fresh = self.fresh[:, None]
        if active is not None:
            fresh = fresh & active
        self.pid_pos.prev = torch.where(fresh, pos_body, self.pid_pos.prev)
        self.pid_vel.prev = torch.where(fresh, 0.0, self.pid_vel.prev)
        if active is None:
            self.fresh.zero_()
        else:
            self.fresh = self.fresh & ~active[:, 0]

        g = self.g
        takeoff_z = g["takeoff_z"]
        if takeoff_z is not None:
            low = position[:, 2:3] < takeoff_z
            target_pos = torch.cat(
                (torch.where(low, position[:, :2], target_pos[:, :2]), target_pos[:, 2:3]), dim=-1
            )
            if target_vel is not None:
                target_vel = torch.cat(
                    (torch.where(low, 0.0, target_vel[:, :2]), target_vel[:, 2:3]), dim=-1
                )
        desired = _body_yaw(target_pos, cos_yaw, sin_yaw)
        if target_vel is None:
            vel_sp = self.pid_pos.update(desired, pos_body, self.lim_pos, active)
        else:
            # plan-track.md velocity feed-forward: add it before the position-loop clamp.
            vel_sp = self.pid_pos.update(desired, pos_body, None, active)
            vel_sp = vel_sp + _body_yaw(target_vel, cos_yaw, sin_yaw)
            vel_sp = vel_sp.clamp(-self.lim_pos, self.lim_pos)
        vx, vy, vz = self.pid_vel.update(vel_sp, vel_body, self.lim_vel, active).unbind(-1)

        roll = (-vy).clamp(-g["rp_limit"], g["rp_limit"])
        pitch = vx.clamp(-g["rp_limit"], g["rp_limit"])
        # The reference expert applies thrustMin, the u16 range and the RPYT
        # firmware cap. The policy emits send_setpoint values before commander decode.
        thrust = (vz * g["thrust_scale"] + g["thrust_base"]).clamp_min(g["thrust_min"])
        thrust = thrust.clamp(0.0, 65535.0).clamp_max(self.max_thrust)
        # Wrap to [-180, 180) degrees, then use the cflib clockwise convention.
        yaw_error = (g["yaw_target"] - log[:, 8] + 180.0).remainder(360.0) - 180.0
        yaw_rate = -(g["yaw_kp"] * yaw_error).clamp(-g["yawrate_max"], g["yawrate_max"])
        return torch.stack((roll, pitch, yaw_rate, thrust), dim=-1)

    def integral_features(self):
        pos_z = self.pid_pos.ki[2] * self.pid_pos.integ[:, 2:3]
        vel = self.pid_vel.ki * self.pid_vel.integ
        return torch.cat((pos_z, vel), dim=-1)


class TorchMLPPolicy:
    """Stateful policy over cflib telemetry and targets in the takeoff frame.

    ``hash`` is cfsim's weights hash. ``source_sha256`` also identifies the source
    NPZ's metadata and scaling. Use ``dtype=torch.float64`` for CPU parity diagnostics.
    """

    def __init__(self, checkpoint, n, device, dtype):
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("policy dtype must be torch.float32 or torch.float64")
        self.device, self.dtype = torch.device(device), dtype
        self.obs_version = checkpoint["obs_spec_version"]
        if checkpoint["obs_dim"] != _OBS_DIMS.get(self.obs_version):
            raise ValueError(f"unsupported observation layout for v{self.obs_version}")
        self.metadata = checkpoint["metadata"]
        self.meta = checkpoint["meta"]
        self.features = tuple(checkpoint["features"])
        self.hash = checkpoint["weights_hash"]
        self.source_sha256 = checkpoint["source_sha256"]
        self.task = self.metadata.get("task", "track" if self.obs_version == 3 else "fly_to")
        speed = self.metadata.get("max_target_speed")
        self.max_target_speed = float(speed) if self.obs_version == 3 and speed is not None else None

        n_layers = sum(name.startswith("W") and name[1:].isdigit() for name in checkpoint)
        if n_layers == 0:
            raise ValueError("policy checkpoint has no layers")
        self.layers = [
            (checkpoint[f"W{i}"].to(device=self.device, dtype=dtype),
             checkpoint[f"b{i}"].to(device=self.device, dtype=dtype))
            for i in range(n_layers)
        ]
        self.obs_mean = checkpoint["obs_mean"].to(device=self.device, dtype=dtype)
        self.obs_std = checkpoint["obs_std"].to(device=self.device, dtype=dtype)
        self.act_scale = checkpoint["act_scale"].to(device=self.device, dtype=dtype)
        self.act_offset = checkpoint["act_offset"].to(device=self.device, dtype=dtype)
        self.out_margin = checkpoint["out_margin"]
        self.activation = _ACTIVATIONS[checkpoint["activation"]]
        self._prev_scale = torch.as_tensor(_PREV_ACTION_SCALE, device=self.device, dtype=dtype)
        self._prev_offset = torch.as_tensor(_PREV_ACTION_OFFSET, device=self.device, dtype=dtype)
        self._expert = checkpoint["expert"] if self.obs_version >= 2 else None
        self._alloc(n)

    @classmethod
    def load(cls, path, n, device, *, dtype=torch.float32) -> TorchMLPPolicy:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        return cls(checkpoint, n, device, dtype)

    def _alloc(self, n):
        self.n = int(n)
        # runtime/obs.py PREV_ACTION_RESET is the zero RPYT unlock packet.
        self.last_action = torch.zeros((self.n, 4), device=self.device, dtype=self.dtype)
        self.shadow = None
        if self._expert is not None:
            self.shadow = _ShadowExpert(self.n, self._expert, self.device, self.dtype)

    def reset(self, mask=None):
        """Reset every row or the rows selected by a boolean mask or index array."""
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        else:
            mask = torch.as_tensor(mask, device=self.device)
            if mask.dtype != torch.bool:
                selected = torch.zeros(self.n, dtype=torch.bool, device=self.device)
                selected[mask] = True
                mask = selected
        self.last_action.masked_fill_(mask[:, None], 0.0)
        if self.shadow is not None:
            self.shadow.reset(mask)

    @torch.no_grad()
    def warm_hover(self, mask, log, thrust, *, height_offset=None):
        """Seed an air spawn from the current measurement and held hover command."""
        self.reset(mask)
        rows = mask[:, None]
        hover = torch.cat((torch.zeros_like(log[:, :3]), thrust[:, None]), dim=1)
        self.last_action = torch.where(rows, hover, self.last_action)
        if self.shadow is None:
            return
        shadow = self.shadow
        yaw = log[:, 8] * _D2R
        cosine, sine = yaw.cos(), yaw.sin()
        position = log[:, :3]
        if height_offset is not None:
            position = torch.cat((position[:, :2], position[:, 2:3] + height_offset[:, None]), dim=1)
        for pid, measured in ((shadow.pid_pos, position), (shadow.pid_vel, log[:, 3:6])):
            pid.prev = torch.where(rows, _body_yaw(measured, cosine, sine), pid.prev)
        gains = shadow.g
        pid = shadow.pid_vel
        factor = gains["thrust_scale"] * pid.ki[2]
        integral = (thrust - gains["thrust_base"]) / torch.where(factor != 0, factor, 1.0)
        integral = torch.where(factor != 0, integral, 0.0)
        limit = pid.i_limit[2]
        integral = torch.where(limit != 0, integral.clamp(-limit, limit), integral)
        pid.integ[:, 2] = torch.where(mask, integral, pid.integ[:, 2])
        shadow.fresh = shadow.fresh & ~mask

    @torch.no_grad()
    def act(self, log, target, *, active=None, height_offset=None):
        """Return batched roll, pitch, yaw rate and thrust in send_setpoint units."""
        log = torch.as_tensor(log, device=self.device, dtype=self.dtype)
        if log.ndim == 1:
            log = log.unsqueeze(0)
        if log.ndim != 2 or log.shape[1] != 13:
            raise ValueError(f"log must be (N, 13), got {tuple(log.shape)}")
        if self.n != log.shape[0]:
            self._alloc(log.shape[0])
        target = torch.as_tensor(target, device=self.device, dtype=self.dtype)
        if target.ndim == 0 or target.shape[-1] not in (3, 6):
            raise ValueError(f"target must have 3 or 6 columns, got {tuple(target.shape)}")
        target = target.broadcast_to((self.n, target.shape[-1]))
        target_pos = target[:, :3]
        if height_offset is not None:
            # The checkpoint's absolute height and takeoff guard use the landed ToF datum.
            log = torch.cat((log[:, :2], log[:, 2:3] + height_offset[:, None], log[:, 3:]), dim=1)
            target_pos = torch.cat((target_pos[:, :2], target_pos[:, 2:3] + height_offset[:, None]), dim=1)
        target_vel = None
        if self.obs_version == 3:
            target_vel = target[:, 3:] if target.shape[1] == 6 else torch.zeros_like(target_pos)
            if self.max_target_speed is not None and target.shape[1] == 6:
                speed = torch.linalg.vector_norm(target_vel, dim=-1, keepdim=True)
                # runtime/mlp.py uses 1e-12 to protect the division in this clamp.
                factor = (self.max_target_speed / speed.clamp_min(1e-12)).clamp_max(1.0)
                target_vel = target_vel * factor

        angles = log[:, 6:9] * _D2R
        sin_yaw, cos_yaw = angles[:, 2].sin(), angles[:, 2].cos()
        fields = [
            target_pos - log[:, :3],
            log[:, 3:6],
            angles[:, :1],
            -angles[:, 1:2],  # legacy stateEstimate.pitch is positive nose up
            sin_yaw[:, None],
            cos_yaw[:, None],
            log[:, 9:12] * _D2R,
            log[:, 2:3],
            log[:, 12:13] - _BATTERY_REFERENCE,
            (self.last_action - self._prev_offset) / self._prev_scale,
        ]
        rows = None if active is None else active[:, None]
        if self.shadow is not None:
            self.shadow.act(log, target_pos, target_vel, cos_yaw, sin_yaw, rows)
            fields.append(self.shadow.integral_features())
        if target_vel is not None:
            fields.append(target_vel)

        h = (torch.cat(fields, dim=-1) - self.obs_mean) / self.obs_std
        for weight, bias in self.layers[:-1]:
            h = self.activation(h @ weight + bias)
        weight, bias = self.layers[-1]
        # runtime/mlp.py defines normalized actions in [-1, 1].
        normalized = ((1.0 + self.out_margin) * (h @ weight + bias).tanh()).clamp(-1.0, 1.0)
        action = normalized * self.act_scale + self.act_offset
        self.last_action = action.clone() if rows is None else torch.where(rows, action, self.last_action)
        return action
