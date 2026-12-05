"""Batched, randomized versions of the fixedwing.eval_pilot Goal streams."""

import math

import torch

from contracts.api import messages as msg

# fixedwing.eval_pilot: nominal reference window from plan-aerodeck §9.3.
REFERENCE_S = 30
# OPEN: no source. Match fixedwing.eval_pilot's moving reference curvature.
DEFAULT_LAP_S = 2 * REFERENCE_S
# BIPM conventional gravity; plan-sim §8.4 point-course time budget.
GRAVITY = 9.80665
LEVEL, WAYPOINT, CLIMB, DESCEND, LINE, TURN, EIGHT, MARKER = range(8)
KINDS = ("level", "waypoint", "climb", "descend", "line", "turn", "figure-eight", "marker")
EVENTS = ("ground", "structural", "model_exit", "nonfinite")
WAYPOINT_BEARINGS_DEG = (0, 45, 90, 135, 180)  # fixedwing.eval_pilot.Scenarios, Task N.
WAYPOINT_RANGES_M = (1000, 2000, 3000)  # Same waypoint grid.


def rotate(east, north, heading):
    c, s = heading.cos(), heading.sin()
    return torch.stack((c * east + s * north, c * north - s * east), dim=-1)


def physical_events(wing, rules):
    structural = (wing.load < rules.min_load) | (wing.load > rules.max_load)
    model_exit = wing.exit_axes.any(-1) | (wing.off_map & ~wing.nonfinite)
    return torch.stack((wing.ground, structural, model_exit, wing.nonfinite), dim=-1)


class Courses:
    def __init__(self, env, lap_s):
        self.cfg = env.cfg
        self.terrain = env.terrain
        self.slots = env.slots
        self.lap_s = lap_s
        self.turn_rate = math.tau / lap_s
        self.n = env.n
        self.device = env.device
        self.bearings = torch.tensor(WAYPOINT_BEARINGS_DEG, device=self.device).deg2rad()
        self.ranges = torch.tensor(WAYPOINT_RANGES_M, device=self.device, dtype=torch.float32)
        self.highest = torch.zeros((), device=self.device)
        if math.isfinite(self.terrain.half_width_m):
            edge = self.terrain.half_width_m
            grid = torch.arange(-edge, edge + self.terrain.cell_m, self.terrain.cell_m, device=self.device)
            self.highest = self.terrain.height(torch.cartesian_prod(grid, grid)).amax()
        self.origin = torch.zeros((self.n, 3), device=self.device)
        self.start = torch.zeros_like(self.origin)
        self.heading = torch.zeros_like(self.origin[:, 0])
        self.direction = torch.ones_like(self.heading)
        self.speed = torch.zeros_like(self.heading)
        self.turn_scale = torch.ones_like(self.speed)
        self.kind = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.deadline = torch.zeros_like(self.kind)

    def reset(self, mask, *, kind=None, draws=None):
        """Resample courses for selected lanes and return initial flight geometry."""
        cfg = self.cfg
        # Sample scenario families evenly so the 15 waypoint variants do
        # not dominate. Rotation and reflection preserve the scripted profiles.
        if kind is None:
            kind = torch.randint(len(KINDS), (self.n,), device=self.device)
        if draws is None:
            draws = torch.rand((7, self.n), device=self.device)
        yaw, reflection, marker_u, jitter_u, trim_u, bearing_u, range_u = draws.unbind()
        trim = (trim_u * self.slots.trim_speed.shape[1]).long()
        mid = self.slots.trim_speed.shape[1] // 2
        trim = torch.where(kind == LEVEL, trim, mid)
        speed = self.slots.trim_speed.gather(1, trim[:, None]).squeeze(1)
        heading = yaw * math.tau
        direction = torch.where(reflection < 0.5, -1.0, 1.0)  # Equal-probability reflection.
        marker = kind == MARKER
        marker_range = cfg.start.range_min_m + marker_u * (cfg.start.range_max_m - cfg.start.range_min_m)
        start_xy = rotate(torch.zeros_like(heading), torch.where(marker, -marker_range, 0.0), heading)
        start_alt = torch.where(marker, self.terrain.height(start_xy), self.highest) + cfg.start.height_agl_m
        start = torch.cat((start_xy, start_alt[:, None]), dim=-1)
        # Marker geometry matches GameEnv's start box and heading jitter.
        jitter = math.radians(cfg.start.heading_spread_deg) * (2 * jitter_u - 1)
        flight_heading = heading + torch.where(marker, jitter, 0.0)

        waypoint = kind == WAYPOINT
        bearing = self.bearings[(bearing_u * len(self.bearings)).long()] * direction
        distance = self.ranges[(range_u * len(self.ranges)).long()]
        east = torch.where(waypoint, distance * bearing.sin(), 0.0)
        east = east + torch.where(kind == LINE, cfg.rules.tag_m * direction, 0.0)
        north = torch.where(waypoint, distance * bearing.cos(), 0.0)
        origin_xy = torch.where(marker[:, None], 0.0, start_xy + rotate(east, north, heading))
        altitude_step = cfg.rules.tag_m * ((kind == CLIMB).float() - (kind == DESCEND).float())
        origin_z = torch.where(marker, self.terrain.height(origin_xy) + cfg.start.height_agl_m,
                               start_alt + altitude_step)
        origin = torch.cat((origin_xy, origin_z[:, None]), dim=-1)

        low = self.slots.trim_speed[:, 0]
        radius = low.square() / (GRAVITY * math.sqrt(cfg.rules.max_load**2 - 1))
        point_seconds = (torch.where(marker, marker_range, distance) + math.tau * radius) / low
        moving_seconds = torch.where(kind == EIGHT, 2 * self.lap_s,
                                     torch.where(kind == TURN, self.lap_s, REFERENCE_S))
        seconds = torch.where(waypoint | marker, point_seconds, moving_seconds)
        deadline = (seconds / cfg.clock.brain_dt).ceil().long() * cfg.clock.ticks_per_step

        self.origin.copy_(torch.where(mask[:, None], origin, self.origin))
        self.start.copy_(torch.where(mask[:, None], start, self.start))
        self.heading.copy_(torch.where(mask, heading, self.heading))
        self.direction.copy_(torch.where(mask, direction, self.direction))
        self.speed.copy_(torch.where(mask, speed, self.speed))
        # Coordinated level turn at the configured structural load (§8.4).
        turn_scale = speed.square() / (GRAVITY * math.sqrt(cfg.rules.max_load**2 - 1))
        self.turn_scale.copy_(torch.where(mask, turn_scale, self.turn_scale))
        self.kind.copy_(torch.where(mask, kind, self.kind))
        self.deadline.copy_(torch.where(mask, deadline, self.deadline))
        return start, flight_heading, trim

    @property
    def point(self):
        return (self.kind == WAYPOINT) | (self.kind == MARKER)

    def goal(self, ticks):
        time = ticks * self.cfg.clock.dt
        angle = self.turn_rate * (time % self.lap_s)
        turn = (self.kind == TURN) | (self.kind == EIGHT)
        point = self.point
        sign = self.direction * torch.where((self.kind == EIGHT) & (time >= self.lap_s), -1, 1)
        radius = self.speed / self.turn_rate
        east = torch.where(turn, sign * radius * (1 - angle.cos()), 0.0)
        north = torch.where(turn, radius * angle.sin(), self.speed * time)
        ve = torch.where(turn, sign * self.speed * angle.sin(), 0.0)
        vn = torch.where(turn, self.speed * angle.cos(), self.speed)
        pos_xy = self.origin[:, :2] + torch.where(point[:, None], 0.0, rotate(east, north, self.heading))
        vel_xy = torch.where(point[:, None], 0.0, rotate(ve, vn, self.heading))
        return torch.cat((pos_xy, self.origin[:, 2:], vel_xy, torch.zeros_like(self.origin[:, 2:])), dim=-1)

    def captured(self, position, goal):
        return self.point & ((position[:, :2] - goal[:, :2]).norm(dim=-1) <= self.cfg.rules.reach_m)

    def path_error(self, position):
        """Distance to the point segment, straight line, circle or figure eight."""
        delta = position - self.origin
        point, eight = self.point, self.kind == EIGHT
        route = self.origin - self.start
        route_squared = route.square().sum(dim=-1)
        # A segment projection is bounded by its start and end.
        fraction = (((position - self.start) * route).sum(dim=-1)
                    / torch.where(point, route_squared, 1.0)).clamp(0, 1)
        segment_error = (position - self.start - fraction[:, None] * route).norm(dim=-1)
        lateral = self.heading.cos() * delta[:, 0] - self.heading.sin() * delta[:, 1]
        longitudinal = self.heading.sin() * delta[:, 0] + self.heading.cos() * delta[:, 1]
        radius = self.speed / self.turn_rate
        center = self.direction * radius
        radial = (torch.hypot(lateral - center, longitudinal) - radius).abs()
        opposite = (torch.hypot(lateral + center, longitudinal) - radius).abs()
        radial = torch.where(eight, radial.minimum(opposite), radial)
        cross = torch.where((self.kind == TURN) | eight, radial, lateral)
        return torch.where(point, segment_error, torch.hypot(cross, delta[:, 2]))

    def tracking(self, wing, reference):
        displacement = wing.pos - reference[:, msg.GOAL_POS]
        velocity = (wing.vel - reference[:, msg.GOAL_VEL]).norm(dim=-1)
        # The moving reference also carries phase and a velocity profile.
        # Point courses use distance remaining along their own approach scale.
        secondary = torch.where(self.point, displacement[:, :2].norm(dim=-1),
                                displacement.norm(dim=-1) + velocity * self.cfg.clock.brain_dt)
        route_m = (self.origin[:, :2] - self.start[:, :2]).norm(dim=-1)
        return self.path_error(wing.pos), secondary, torch.where(self.point, route_m, self.turn_scale)
