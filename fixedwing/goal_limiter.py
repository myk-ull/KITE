"""Limit fixed-wing Goals at the brain clock before the low-level pilot."""

import torch

from aerodeck.runtime.deck import GRAVITY

from .limits import BETA_MAX, LOAD_MIN
from .pilot import interpolate, schedule


def _angle(angle):
    return torch.atan2(angle.sin(), angle.cos())


def _unit(vector, fallback):
    length = vector.norm(dim=-1, keepdim=True)
    return torch.where(length > 0, vector / torch.where(length > 0, length, 1), fallback)


def limit_goal(slots, flight, goal, previous, dt, *, load_fraction, max_load, pilot_cfg,
               min_load=LOAD_MIN):
    """Limit a batched ENU reference relative to the preceding flown Goal."""
    min_speed = slots.operational_speed_min
    max_speed = slots.operational_speed_max
    min_speed = torch.where(torch.isfinite(min_speed), min_speed, slots.trim_speed[:, 0])
    max_speed = torch.where(torch.isfinite(max_speed), max_speed, slots.trim_speed[:, -1])
    speed = flight.speed
    selection = schedule(slots.trim_speed, speed)
    trim_velocity = interpolate(slots.trim_state[..., :3], selection)
    trim_throttle = interpolate(slots.trim_controls[..., -1], selection)
    deck = slots.deck

    east = torch.stack((torch.ones_like(speed), torch.zeros_like(speed)), -1)
    track = _unit(flight.vel[:, :2], east)
    previous_track = _unit(previous[:, 3:5], track)
    raw = goal[:, 3:]
    raw_speed = raw.norm(dim=-1)
    ray = _unit(raw, _unit(previous[:, 3:], torch.cat((track, torch.zeros_like(speed[:, None])), -1)))

    # A near-term lead is part of the Goal interface. Convert independent
    # position error to a velocity request before applying the same limits
    # to it, so a position step cannot route around the velocity guard.
    offset = goal[:, :3] - flight.pos
    lead = (offset * ray).sum(-1).clamp_min(0).minimum(raw_speed * dt)
    error = offset - lead[:, None] * ray
    tangent = _unit(ray[:, :2], track)
    along = (error[:, :2] * tangent).sum(-1, keepdim=True) * tangent
    if hasattr(slots, "guidance_rates"):
        roll, pitch, forward = interpolate(slots.guidance_rates, selection).unbind(-1)
        separation = pilot_cfg.bandwidth_separation
        xy_correction = (
            along * (forward / separation)[:, None]
            + (error[:, :2] - along) * (roll / separation**2)[:, None]
        )
        z_correction = error[:, 2] * pitch / separation
    else:
        xy_correction = error[:, :2] / pilot_cfg.position_time_s
        z_correction = error[:, 2] / pilot_cfg.climb_time_s
    requested = raw + torch.cat((xy_correction, z_correction[:, None]), -1)

    # Level-turn kinematics (§8.4) and lift proportional to V². Retain the
    # deck's operational stall margin before reserving part of the load range.
    available_load = (speed / min_speed).square().clamp(1, max_load)
    reserve = load_fraction * (available_load - 1)
    vertical_accel = GRAVITY * reserve
    turn_step = GRAVITY * (reserve * (2 + reserve)).sqrt() * dt / speed.clamp_min(min_speed)

    # fwteacher.md ties fast course steps to sideslip and finite rudder
    # authority. Use the remaining model beta range as a tracking-error
    # budget (OPEN: no deck-specific course-to-sideslip model).
    slip_room = (BETA_MAX - flight.beta.abs()).clamp_min(0)
    track_course = torch.atan2(track[:, 1], track[:, 0])
    previous_course = torch.atan2(previous_track[:, 1], previous_track[:, 0])
    requested_track = _unit(requested[:, :2], previous_track)
    course = torch.atan2(requested_track[:, 1], requested_track[:, 0])
    course_margin = load_fraction * slip_room
    error = _angle(course - track_course)
    target_course = track_course + error.clamp(-course_margin, course_margin)
    step = _angle(target_course - previous_course)
    course_step = step.clamp(-turn_step, turn_step)

    # At the current airspeed the trim drag is balanced by trim thrust.
    # The propulsive work available above and below trim gives the change
    # of speed over this interval (plan-aerodeck §9.1, small-angle estimate).
    throttle = torch.stack((torch.zeros_like(speed), trim_throttle, torch.ones_like(speed)), -1)
    thrust, _ = deck.power_at(speed[:, None].expand_as(throttle), throttle)
    thrust = thrust[..., 0]
    projection = (deck.thrust_axis * _unit(trim_velocity, deck.thrust_axis)).sum(-1).clamp_min(0)
    decel = (thrust[:, 1] - thrust[:, 0]).clamp_min(0) * projection / deck.mass
    accel = (thrust[:, 2] - thrust[:, 1]).clamp_min(0) * projection / deck.mass
    previous_speed = previous[:, 3:].norm(dim=-1)
    last_speed = previous_speed.clamp(min_speed, max_speed)
    target_speed = requested.norm(dim=-1).clamp(min_speed, max_speed)
    next_speed = last_speed + (target_speed - last_speed).clamp(-decel * dt, accel * dt)

    # Recovering from a descent trades altitude for kinetic energy. Use the
    # available speed headroom and the zero-net-work estimate in fwteacher.md.
    climb_limit = slots.best_climb_rate.nan_to_num(nan=0.0).clamp_min(0).minimum(next_speed)
    sink_limit = (reserve * (max_speed.square() - speed.square()).clamp_min(0)).sqrt().minimum(next_speed)
    target_climb = requested[:, 2].clamp(-sink_limit, climb_limit)
    last_climb = previous[:, 5]
    climb = last_climb + (target_climb - last_climb).clamp(-vertical_accel * dt, vertical_accel * dt)
    # If a speed reduction and climb slew conflict, retain enough of the
    # last speed to carry the slewed vertical component.
    next_speed = next_speed.maximum(climb.abs())
    horizontal = (next_speed.square() - climb.square()).clamp_min(0).sqrt()
    last_gamma = torch.atan2(last_climb, previous[:, 3:5].norm(dim=-1))
    requested_gamma = torch.atan2(climb, horizontal)
    mean_speed = (previous_speed + next_speed) / 2
    radians_per_g = GRAVITY * dt / mean_speed

    # Flight-path normal load is cos(gamma) + V * d(gamma)/dt / g.
    # A vertical-speed slew alone no longer bounds this load as the path
    # steepens. Use the smaller gravity projection along the candidate
    # arc for the descent bound, and 1 g for the pull-up bound.
    gravity_floor = last_gamma.cos().minimum(requested_gamma.cos())
    down_reserve = load_fraction * (available_load - 1).clamp_max(1 - min_load)
    down_margin = (gravity_floor - 1 + down_reserve).clamp_min(0)
    gamma_step = (requested_gamma - last_gamma).clamp(-down_margin * radians_per_g, reserve * radians_per_g)
    gamma = last_gamma + gamma_step

    # Course and flight-path changes share the available normal lift. The
    # axes are orthogonal in the velocity frame. Use the part of the load
    # budget left after the vertical change to steer the guarded course.
    cos_gamma = ((last_gamma + gamma) / 2).cos().clamp_min(0)
    vertical_load = cos_gamma + gamma_step / radians_per_g
    joint_limit = torch.where(vertical_load < 0, (down_reserve - 1).clamp_min(0), 1 + reserve)
    lateral_load = (joint_limit.square() - vertical_load.square()).clamp_min(0).sqrt()
    joint_turn_step = radians_per_g * lateral_load / torch.where(cos_gamma > 0, cos_gamma, 1)
    course = previous_course + course_step.clamp(-joint_turn_step, joint_turn_step)
    horizontal = next_speed * gamma.cos().clamp_min(0)
    velocity = torch.stack((horizontal * course.cos(), horizontal * course.sin(), next_speed * gamma.sin()), -1)
    lead_time = lead / torch.where(raw_speed > 0, raw_speed, 1)
    return torch.cat((flight.pos + velocity * lead_time[:, None], velocity), -1)
