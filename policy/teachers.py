"""Scripted policies for the simulated game."""

from dataclasses import dataclass
from math import isfinite, pi

import torch

from contracts.api import QUAD_GOAL_SPEED_MPS, room_to_game

from .brains import GoalTransform, inverse_radial_tanh, unit
from .observe import GRAVITY, PHYSICS_DT_S, SCALES, _runner_frame, rotate_z


@dataclass(frozen=True)
class TeacherConfig:
    # Estimated position error, plan-quad §7.3's MLP #2 cfsim mean.
    # OPEN: no source for a guaranteed error bound under Flow drift.
    quad_position_margin_m: float = room_to_game(0.13)
    # Cfsim prior's clipped Flow velocity scale, cfsim_prior.estimate.json.
    quad_flow_scale_error: float = 0.08
    # Estimated response horizon, fitted_v1.plant.json pitch +10° p90 rise time.
    quad_response_s: float = 0.33864099365472794
    # OPEN: no source. Reserve half of the available load increment above level trim.
    turn_load_fraction: float = 0.5

    def __post_init__(self):
        if not isfinite(self.quad_response_s) or self.quad_response_s <= 0:
            raise ValueError("quad response time must be positive and finite")
        if not isfinite(self.quad_position_margin_m) or self.quad_position_margin_m < 0:
            raise ValueError("quad position margin must be nonnegative and finite")
        if not 0 <= self.quad_flow_scale_error < 1 or not 0 <= self.turn_load_fraction <= 1:
            raise ValueError("invalid Flow scale error or turn load fraction")


@dataclass(frozen=True)
class TeacherAction:
    actions: torch.Tensor
    transform: GoalTransform

    def sample(self):
        return self.actions

    def mode(self):
        return self.actions

    def goal(self, actions):
        return self.transform.goal(actions)


class QuadTeacher:
    side = "quad"

    def __init__(self, config=TeacherConfig()):
        self.config = config

    def act(self, tokens, memory=None):
        if tokens.side != self.side:
            raise ValueError("quad teacher requires quad tokens")
        other = tokens.view["other"]
        speed = QUAD_GOAL_SPEED_MPS
        # The quad wins only by a 3D sphere-sphere collision (plan-sim §10.2, S20): predicted intercept in 3D,
        # re-planned every brain tick from the fixed-wing's current position and velocity.
        relative_3d = other[:, :3] - tokens.position[:, :3]
        velocity_3d = other[:, 3:6]
        target_velocity = velocity_3d[:, :2]
        a = velocity_3d.square().sum(-1) - speed**2
        b = (relative_3d * velocity_3d).sum(-1)
        c = relative_3d.square().sum(-1)
        discriminant = b.square() - a * c
        denominator = discriminant.clamp_min(0).sqrt() - b
        has_intercept = (discriminant >= 0) & (denominator > 0)
        intercept = c / torch.where(has_intercept, denominator, 1)
        # When no intercept exists, aim ahead over the current closing-time scale.
        approach = c.sqrt() / (speed + velocity_3d.norm(dim=-1))
        lead = torch.where(has_intercept, intercept, approach).minimum(tokens.view["time_left_s"])
        marker = tokens.view["marker"][:, :2]
        from_marker = other[:, :2] - marker
        response = self.config.quad_response_s + tokens.goal_dt_s + PHYSICS_DT_S
        safe_radius = tokens.view["no_go_radius_m"] + self.config.quad_position_margin_m
        estimate_velocity = tokens.view["self"][:, 3:6]
        telemetry = tokens.view.get("telemetry")
        if telemetry is not None:
            _, runner_velocity, _ = _runner_frame(tokens.view, telemetry)
            valid = torch.isfinite(telemetry).all(-1)
            estimate_velocity = torch.where(valid[:, None], runner_velocity, estimate_velocity)
            displacement = room_to_game(telemetry[:, :2].norm(dim=-1))
            # A constant scale s maps true travel to estimated travel. The
            # worst conversion is division by 1 - the clipped scale error.
            scale_error = self.config.quad_flow_scale_error
            safe_radius = safe_radius + torch.where(valid, displacement * scale_error / (1 - scale_error), 0)
        hold_radius = safe_radius + speed * response

        # If the predicted path enters the hold ring, meet its first crossing.
        # A negative entry time keeps that approach point while the fixed-wing
        # passes inside the ring.
        velocity_sq = target_velocity.square().sum(-1)
        radial_motion = (from_marker * target_velocity).sum(-1)
        line_discriminant = radial_motion.square() - velocity_sq * (
            from_marker.square().sum(-1) - hold_radius**2
        )
        moving = velocity_sq > 0
        line_root = line_discriminant.clamp_min(0).sqrt()
        denominator = torch.where(moving, velocity_sq, 1)
        entry = (-radial_motion - line_root) / denominator
        exit = (-radial_motion + line_root) / denominator
        crosses = moving & (line_discriminant >= 0) & (exit >= 0) & (entry <= lead)
        target_offset = from_marker + torch.where(crosses, entry, lead)[:, None] * target_velocity

        quad_offset = tokens.position[:, :2] - marker
        radius = quad_offset.norm(dim=-1)
        east = torch.stack((torch.ones_like(radius), torch.zeros_like(radius)), -1)
        radial = unit(quad_offset, east)
        target_radius = target_offset.norm(dim=-1).clamp_min(hold_radius)
        target_xy = marker + unit(target_offset, radial) * target_radius[:, None]
        # Height of the predicted meeting point (same time as the horizontal aim point), inside the room.
        meet_time = torch.where(crosses, entry.clamp_min(0), lead)
        target_z = other[:, 2:3] + meet_time[:, None] * velocity_3d[:, 2:3]
        target = tokens.room.clamp_game(torch.cat((target_xy, target_z), -1))
        requested = target[:, :2] - tokens.position[:, :2]
        requested = unit(requested) * (requested.norm(dim=-1) / response).clamp_max(speed)[:, None]
        requested = torch.where(other[:, 6:7].bool(), requested, 0)
        # Fence top (judged on truth, plan-sim §10.2): keep the estimate error margin below it and climb no faster
        # than the quad can stop within one response time (same reserve as the no-go ring).
        ceiling = room_to_game(tokens.room.max_z_m) - self.config.quad_position_margin_m
        climb_target = target[:, 2].minimum(torch.full_like(target[:, 2], ceiling))
        climb_request = ((climb_target - tokens.position[:, 2]) / response).clamp(-speed, speed)
        climb_request = climb_request.minimum((ceiling - tokens.position[:, 2]) / response
                                              - estimate_velocity[:, 2].clamp_min(0))
        climb_request = torch.where(other[:, 6].bool(), climb_request, 0)
        # Apply the hold radius to the route as well as the intercept point.
        # Its response-distance reserve covers a lagging radial velocity
        # estimate. The supporting half-plane still allows tangent motion.
        radial_speed = (estimate_velocity[:, :2] * radial).sum(-1)
        coast = (-radial_speed).clamp_min(0) * response
        radial_floor = ((hold_radius + coast - radius) / response).clamp(-speed, speed)
        radial_request = (requested * radial).sum(-1)
        radial_command = radial_request.maximum(radial_floor).clamp_max(speed)
        tangent = requested - radial_request[:, None] * radial
        # Give the radial (no-go ring) correction priority within the 3D speed limit; tangent and climb share
        # the rest in proportion to what they ask for.
        remaining = (speed**2 - radial_command.square()).clamp_min(0).sqrt()
        tangent_norm = tangent.norm(dim=-1)
        other_norm = (tangent_norm.square() + climb_request.square()).sqrt()
        share = (remaining / other_norm.clamp_min(1e-6)).clamp_max(1)
        guarded = radial_command[:, None] * radial + (tangent_norm * share)[:, None] * unit(tangent)
        velocity = torch.cat((guarded, (climb_request * share)[:, None]), -1)
        latent = inverse_radial_tanh(rotate_z(velocity / speed, -tokens.heading))
        return TeacherAction(latent, GoalTransform.from_tokens(tokens)), tokens.critic, memory


class FixedWingTeacher:
    side = "fixedwing"

    def __init__(self, config=TeacherConfig()):
        self.config = config

    @staticmethod
    def _terrain_course(view, course):
        trim = view["capability"]["trim_speed"]
        climb = view["capability"]["climb_rate"]
        radius = view["capability"]["turn_radius"]
        fan = view["terrain_fan"]
        valid = view["terrain_fan_valid"]
        bearings = fan.new_tensor(view["terrain_fan_bearings_deg"]) * (pi / 180)
        duration = radius[:, None] * fan.new_tensor(view["terrain_fan_turn_radii"]) / trim[:, None]
        available = fan - view["contact_radius"][:, None, None]
        reachable = available + climb[:, None, None] * duration[:, None, :]
        feasible = (valid & (reachable >= 0)).all(-1)
        ray = view["heading"][:, None] + bearings
        alignment = (ray - course[:, None]).cos()
        best_aligned = alignment.argmax(-1, keepdim=True)
        best_feasible = torch.where(feasible, alignment, -torch.inf).argmax(-1, keepdim=True)
        worst_clearance = torch.where(valid, reachable, -torch.inf).amin(-1)
        best_clearance = worst_clearance.argmax(-1, keepdim=True)
        has_feasible = feasible.any(-1, keepdim=True)
        selected = torch.where(has_feasible, best_feasible, best_clearance)
        direct = feasible.gather(-1, best_aligned).squeeze(-1)
        chosen_course = torch.where(direct, course, ray.gather(-1, selected).squeeze(-1))
        required = torch.where(valid, -available / duration[:, None], -torch.inf).amax(-1)
        required = torch.where(valid.any(-1), required, climb[:, None])
        chosen_climb = required.gather(-1, selected).squeeze(-1).minimum(climb)
        return chosen_course, chosen_climb

    def _waypoint_guidance(self, tokens, to_marker, track, structural_load):
        view = tokens.view
        caps = view["capability"]
        velocity = view["self"][:, 3:6]
        dt = tokens.goal_dt_s
        reserve = self.config.turn_load_fraction
        airspeed = view["airspeed"]
        distance = to_marker[:, :2].norm(dim=-1)
        height = to_marker[:, 2]
        bearing = torch.atan2(to_marker[:, 1], to_marker[:, 0])
        track_course = torch.atan2(track[:, 1], track[:, 0])
        last = view["last_goal"][:, 3:6]
        last_track = unit(last[:, :2], track)
        last_course = torch.atan2(last_track[:, 1], last_track[:, 0])

        # At the current speed, use the smaller of structural load and the
        # load that preserves the deck's operational stall margin. Budget
        # lateral acceleration from the load increment above upright level
        # flight. This leaves lift available for a changing flight path
        # during descent and recovery. See plan-sim §8.4 for turn kinematics.
        forward = (to_marker[:, :2] * track).sum(-1) > 0
        available_load = (airspeed / tokens.speed_min).square().clamp_min(1).minimum(structural_load)
        lateral_accel = GRAVITY * reserve * (available_load - 1).clamp_max(1)
        turn_rate = lateral_accel / airspeed.clamp_min(tokens.speed_min)
        course, terrain_climb = self._terrain_course(view, bearing)
        error = course - track_course
        error = torch.atan2(error.sin(), error.cos())
        # OPEN: no source for a deck-specific course-error to sideslip model.
        # Use a tracking-error budget from the §6.5 model sideslip margin.
        beta_limit = SCALES["beta"]
        slip_room = (beta_limit - view["beta"].abs()).clamp_min(0)
        course_margin = slip_room * reserve
        target_course = track_course + error.clamp(-course_margin, course_margin)
        change = target_course - last_course
        change = torch.atan2(change.sin(), change.cos())
        # The pilot feeds forward the change in the Goal as well as tracking
        # its value. De-rate that change as sideslip uses up the same margin.
        course_step = turn_rate * (slip_room / beta_limit) * dt
        slewed_course = last_course + change.clamp(-course_step, course_step)
        # The pilot has no previous course sample at reset. Thereafter
        # every change feeds forward, including when a turn rejoins the approach.
        course = torch.where(tokens.episode_start, target_course, slewed_course)

        if view["reach_in_3d"]:
            horizontal_time = distance / velocity[:, :2].norm(dim=-1).clamp_min(tokens.speed_min)
            # After passing the marker, horizontal range alone gives a
            # spurious zero-time intercept. Turning back takes at least this long.
            rejoin_time = error.abs() / torch.where(turn_rate > 0, turn_rate, 1)
            rejoin_time = torch.where(turn_rate > 0, rejoin_time, torch.inf)
            arrival = horizontal_time.maximum(torch.where(forward, 0, rejoin_time)).clamp_min(dt)
            # Keep the flight-path acceleration inside a reserved part of
            # the upright, positive-lift load range. Entry and recovery both
            # start from the previous Goal's vertical speed, including reset.
            normal_reserve = reserve * (structural_load - 1).clamp(0, 1)
            vertical_accel = GRAVITY * normal_reserve
            stopping_speed = (2 * vertical_accel * height.abs()).sqrt()
            # With zero net propulsive work, stopping a descent at the
            # reserved normal acceleration converts its altitude loss into
            # kinetic energy. Bound the sink rate by that speed headroom.
            headroom = (tokens.speed_max.square() - airspeed.square()).clamp_min(0)
            sink_limit = (normal_reserve * headroom).sqrt().minimum(stopping_speed)
            climb_limit = caps["climb_rate"].minimum(stopping_speed)
            climb = (height / arrival).clamp(-sink_limit, climb_limit).maximum(terrain_climb)
            climb_step = vertical_accel * dt
            climb = last[:, 2] + (climb - last[:, 2]).clamp(-climb_step, climb_step)
        else:
            climb = terrain_climb.clamp_min(0)
        return course, climb

    def act(self, tokens, memory=None):
        if tokens.side != self.side:
            raise ValueError("fixed-wing teacher requires fixed-wing tokens")
        view = tokens.view
        self_track, quad = view["self"], view["other"]
        trim = view["capability"]["trim_speed"].clamp(tokens.speed_min, tokens.speed_max)
        limit_radius = view["capability"]["turn_radius"]
        heading_vector = torch.stack((tokens.heading.cos(), tokens.heading.sin()), -1)
        track = unit(self_track[:, 3:5], heading_vector)
        to_marker = view["marker"] - tokens.position
        marker = unit(to_marker[:, :2], track)
        distance = to_marker[:, :2].norm(dim=-1)

        # Plan-sim §8.4 coordinated-turn radius, with lift proportional to V².
        # Use both the structural load encoded in the view and this deck's
        # equivalent level-trim speed, which leaves its stall margin intact.
        structural_load = torch.hypot(torch.ones_like(trim), trim.square() / (GRAVITY * limit_radius))
        speed_load = (trim / tokens.speed_min).square().clamp_min(1)
        turning_load = torch.lerp(torch.ones_like(trim), structural_load.minimum(speed_load),
                                  self.config.turn_load_fraction)
        course_rate = GRAVITY * (turning_load.square() - 1).clamp_min(0).sqrt() / trim

        away = tokens.position - quad[:, :3]
        separation = away.norm(dim=-1)
        relative_velocity = self_track[:, 3:6] - quad[:, 3:6]
        approach = -(relative_velocity * away).sum(-1)
        closing_speed = approach / torch.where(separation > 0, separation, 1)
        radius = view["fixedwing_collision_radius_m"] + view["quad_collision_radius_m"]
        speed_squared = relative_velocity.square().sum(-1)
        closest_time = approach / torch.where(speed_squared > 0, speed_squared, 1)
        closest = away + relative_velocity * closest_time[:, None]
        left = torch.stack((-marker[:, 1], marker[:, 0]), -1)
        turn_side = torch.where((left * away[:, :2]).sum(-1) < 0, -1, 1)
        collision_angle = (radius / separation.clamp_min(radius)).asin()
        reach_time = distance / trim
        # The sphere's apparent size and the available turn angle define
        # when a predicted close pass warrants leaving the marker course.
        closing = (closing_speed > 0) & quad[:, 6].bool()
        closing_time = (separation - radius).clamp_min(0) / torch.where(closing, closing_speed, 1)
        offset = (collision_angle - closing_time * course_rate).clamp_min(0).minimum(course_rate * reach_time)
        near_quad = closing & (closest.norm(dim=-1) <= radius) & (offset > 0)
        bearing = torch.atan2(marker[:, 1], marker[:, 0]) + torch.where(near_quad, turn_side * offset, 0)
        track_course = torch.atan2(track[:, 1], track[:, 0])
        error = bearing - track_course
        error = torch.atan2(error.sin(), error.cos())
        max_correction = course_rate * reach_time
        course = track_course + error.clamp(-max_correction, max_correction)
        course, terrain_climb = self._terrain_course(view, course)
        if view["reach_in_3d"]:
            # Fly the vertical line of sight to the sphere centre. The pilot
            # limits both directions by the deck's excess-power climb rate.
            climb_limit = view["capability"]["climb_rate"].minimum(trim)
            horizontal_speed = self_track[:, 3:5].norm(dim=-1)
            arrival_time = distance / torch.where(horizontal_speed > 0, horizontal_speed, trim)
            marker_climb = (to_marker[:, 2] / arrival_time.clamp_min(tokens.goal_dt_s)).clamp(-climb_limit, climb_limit)
            climb = marker_climb.maximum(terrain_climb)
        else:
            climb = terrain_climb.clamp_min(0)
        # Climb away from a quad below the fixed-wing using the deck's
        # excess-power climb rate and the time left to gain vertical clearance.
        can_climb_away = near_quad & (away[:, 2] >= 0) & (closest[:, 2] >= 0)
        avoidance_climb = (radius - closest[:, 2]).clamp_min(0) / closest_time.clamp_min(tokens.goal_dt_s)
        avoidance_climb = avoidance_climb.minimum(view["capability"]["climb_rate"])
        climb = torch.where(can_climb_away, climb.maximum(avoidance_climb), climb)
        previous_xy = unit(view["last_goal"][:, 3:5], track)
        previous_course = torch.atan2(previous_xy[:, 1], previous_xy[:, 0])
        change = course - previous_course
        change = torch.atan2(change.sin(), change.cos())
        course_step = course_rate * tokens.goal_dt_s
        # Slew the close-quad correction. A direct marker bearing already
        # changes continuously, and LQR starts with no course-rate history.
        slewed_course = previous_course + change.clamp(-course_step, course_step)
        course = torch.where(near_quad & ~tokens.episode_start, slewed_course, course)
        # Ease from the sampled launch trim to cruise. At small flight-path
        # angles the deck's excess power gives dV/dt = g * climb_rate / V.
        # A synchronized prior Goal is present at reset and throughout rollout.
        previous_speed = view["last_goal"][:, 3:6].norm(dim=-1).clamp(tokens.speed_min, tokens.speed_max)
        acceleration = GRAVITY * view["capability"]["climb_rate"] / trim
        speed_step = acceleration * tokens.goal_dt_s
        speed = previous_speed + (trim - previous_speed).clamp(-speed_step, speed_step)

        waypoint_course, waypoint_climb = self._waypoint_guidance(tokens, to_marker, track, structural_load)
        # The load- and speed-limited marker course whenever the fixed-wing is not evading a predicted collision.
        waypoint_only = ~near_quad
        course = torch.where(waypoint_only, waypoint_course, course)
        climb = torch.where(waypoint_only, waypoint_climb, climb)
        # Root cause of the opposed structural failures (runs/check-v4): the evasion climb switched from descent to
        # full climb in one Goal, and the pilot's pull-up exceeded 3.8 g. Slew the climb change within the same
        # load reserve as the course: a vertical flight-path change at load n gives d(climb)/dt <= g (n - 1).
        previous_climb = view["last_goal"][:, 5]
        climb_step = GRAVITY * (turning_load - 1).clamp_min(0) * tokens.goal_dt_s
        slewed_climb = previous_climb + (climb - previous_climb).clamp(-climb_step, climb_step)
        climb = torch.where(tokens.episode_start, climb, slewed_climb)
        climb = climb.clamp(-speed, speed)  # Total airspeed bounds its vertical component.
        horizontal = (speed.square() - climb.square()).clamp_min(0).sqrt()
        direction = torch.stack((horizontal * course.cos(), horizontal * course.sin(), climb), -1) / speed[:, None]
        # Lead the waypoint by the distance flown during this Goal interval.
        waypoint = rotate_z(direction * (speed / tokens.speed_max)[:, None], -tokens.heading)
        speed_width = tokens.speed_max - tokens.speed_min
        target_speed = 2 * (speed - tokens.speed_min) / torch.where(speed_width > 0, speed_width, 1) - 1
        last_inside = torch.nextafter(torch.ones_like(target_speed), torch.zeros_like(target_speed))
        speed_latent = target_speed.clamp(-last_inside, last_inside).atanh()
        latent = torch.cat((inverse_radial_tanh(waypoint), speed_latent[:, None]), -1)
        return TeacherAction(latent, GoalTransform.from_tokens(tokens)), tokens.critic, memory
