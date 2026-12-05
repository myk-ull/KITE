"""Scripted policies for the simulated game."""

from dataclasses import dataclass
from math import pi

import torch

from contracts.api import QUAD_GOAL_SPEED_MPS

from .brains import GoalTransform, inverse_radial_tanh, unit
from .observe import rotate_z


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

    def act(self, tokens, memory=None):
        if tokens.side != self.side:
            raise ValueError("quad teacher requires quad tokens")
        other = tokens.view["other"]
        relative = other[:, :2] - tokens.position[:, :2]
        target_velocity = other[:, 3:5]
        speed = QUAD_GOAL_SPEED_MPS
        # The virtual tag is a horizontal cylinder (plan-sim §10.2).
        a = target_velocity.square().sum(-1) - speed**2
        b = (relative * target_velocity).sum(-1)
        c = relative.square().sum(-1)
        discriminant = b.square() - a * c
        denominator = discriminant.clamp_min(0).sqrt() - b
        has_intercept = (discriminant >= 0) & (denominator > 0)
        intercept = c / torch.where(has_intercept, denominator, 1)
        # When no intercept exists, aim ahead over the current closing-time scale.
        approach = c.sqrt() / (speed + target_velocity.norm(dim=-1))
        lead = torch.where(has_intercept, intercept, approach).minimum(tokens.view["time_left_s"])
        target_xy = other[:, :2] + lead[:, None] * target_velocity
        target = tokens.room.clamp_game(torch.cat((target_xy, tokens.position[:, 2:]), -1))
        displacement = (target - tokens.position) / (speed * tokens.goal_dt_s)
        displacement = torch.where(other[:, 6:7].bool(), displacement, 0)
        latent = inverse_radial_tanh(rotate_z(displacement, -tokens.heading))
        return TeacherAction(latent, GoalTransform.from_tokens(tokens)), tokens.critic, memory


class FixedWingTeacher:
    side = "fixedwing"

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
        required = torch.where(valid, -available / duration[:, None], 0).amax(-1).clamp_min(0)
        chosen_climb = required.gather(-1, selected).squeeze(-1).minimum(climb)
        return chosen_course, chosen_climb

    def act(self, tokens, memory=None):
        if tokens.side != self.side:
            raise ValueError("fixed-wing teacher requires fixed-wing tokens")
        view = tokens.view
        self_track, quad = view["self"], view["other"]
        trim, turn_radius = view["capability"]["trim_speed"], view["capability"]["turn_radius"]
        heading_vector = torch.stack((tokens.heading.cos(), tokens.heading.sin()), -1)
        marker = unit(view["marker"][:, :2] - tokens.position[:, :2], heading_vector)
        away = tokens.position[:, :2] - quad[:, :2]
        separation = away.norm(dim=-1)
        away_unit = unit(away, heading_vector)
        relative_speed = self_track[:, 3:5] - quad[:, 3:5]
        closing_speed = -(relative_speed * away_unit).sum(-1).clamp_max(0)
        tag_radius = view["tag_radius_m"]
        # The time to turn through one radian is r/V. Begin steering away
        # when the closing time to the tag radius fits inside that interval.
        closing_range = closing_speed * turn_radius / trim
        remaining = (separation - tag_radius).clamp_min(0)
        weight = (1 - remaining / torch.where(closing_range > 0, closing_range, 1)).clamp(0, 1)
        close = ((closing_range > 0) | (separation <= tag_radius)) & quad[:, 6].bool()
        weight = torch.where(close, weight, 0)
        left = torch.stack((-marker[:, 1], marker[:, 0]), -1)
        turn = torch.where((left * away_unit).sum(-1, keepdim=True) >= 0, left, -left)
        direction = torch.lerp(marker, turn, weight[:, None])
        course = torch.atan2(direction[:, 1], direction[:, 0])
        course, climb = self._terrain_course(view, course)
        speed = torch.lerp(trim, tokens.speed_max, weight).clamp(tokens.speed_min, tokens.speed_max)
        horizontal = (speed.square() - climb.square()).clamp_min(0).sqrt()
        direction = torch.stack((horizontal * course.cos(), horizontal * course.sin(), climb), -1) / speed[:, None]
        # Lead the waypoint by the distance flown during this Goal interval.
        waypoint = rotate_z(direction * (speed / tokens.speed_max)[:, None], -tokens.heading)
        speed_width = tokens.speed_max - tokens.speed_min
        target_speed = 2 * (speed - tokens.speed_min) / torch.where(speed_width > 0, speed_width, 1) - 1
        last_inside = torch.nextafter(torch.ones_like(target_speed), torch.zeros_like(target_speed))
        latent = torch.cat((inverse_radial_tanh(waypoint), target_speed.clamp(-last_inside, last_inside).atanh()[:, None]), -1)
        return TeacherAction(latent, GoalTransform.from_tokens(tokens)), tokens.critic, memory
