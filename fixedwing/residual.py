"""Bounded torch residual for the airspeed-scheduled fixed-wing pilot."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, log, tau

import torch
from torch import nn
from torch.distributions import Normal

from aerodeck import schema
from aerodeck.analytic.mass import CLASS_MTOW_KG
from aerodeck.grammar.design import DESIGN_SPEC, FIELD_INDEX
from aerodeck.runtime.envelope import STALL_MARGIN
from aerodeck.runtime.sim import quat_rotate
from aerodeck.runtime.trust import MOMENT_POWERS
from aerodeck.surrogate.loss import DELTA_DX, at_alpha_zero
from aerodeck.surrogate.model import DELTA_ZERO
from contracts.api import messages

from .body import ned_enu
from .limits import SPEED_MAX
from .pilot import GOAL_HZ, LQRPilot

CONTROL_SIZE = len(schema.CHANNELS) + 1
POWER_PAIRS = (*MOMENT_POWERS, ("main_inboard_sym", "CL"))  # Aerodeck A.3 channel functions.
SPAN_MAX = DESIGN_SPEC[FIELD_INDEX["wing_span"]].bounds[1]
FEATURE_SIZE = 10 + 6 + CONTROL_SIZE + 4 + len(POWER_PAIRS)


@dataclass(frozen=True)
class ResidualConfig:
    # OPEN: no source. Start with 5% of full channel travel (plan-sim §6.7).
    authority_fraction: float = 0.05
    # OPEN: no source. Initial network width and rollout exploration.
    hidden_size: int = 32
    initial_log_std: float = -3.0

    def __post_init__(self):
        # A fraction of full actuator travel is in [0, 1].
        if not 0 <= self.authority_fraction <= 1:
            raise ValueError("authority_fraction must be between zero and one")
        if self.hidden_size < 1 or not isfinite(self.initial_log_std):
            raise ValueError("residual hidden size must be positive and initial log-std must be finite")


class ResidualPilot(nn.Module):
    """Batched Pilot plus a Gaussian policy over normalized control offsets."""

    version = "residual-0.1"
    feature_size = FEATURE_SIZE

    def __init__(self, base: LQRPilot, net: nn.Module | None = None, *, cfg=ResidualConfig()):
        super().__init__()
        self.base = base
        self.cfg = cfg
        self.enabled = True
        if net is None:
            output = nn.Linear(cfg.hidden_size, CONTROL_SIZE)
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)
            net = nn.Sequential(nn.Linear(FEATURE_SIZE, cfg.hidden_size), nn.Tanh(), output)
        self.net = net
        self.log_std = nn.Parameter(torch.full((CONTROL_SIZE,), cfg.initial_log_std, dtype=torch.float32))
        self.register_buffer("_power_channels", torch.tensor([schema.CHANNELS.index(c) for c, _ in POWER_PAIRS]),
                             persistent=False)
        self.register_buffer("_power_coeffs", torch.tensor([schema.COEFFS.index(k) for _, k in POWER_PAIRS]),
                             persistent=False)

    @property
    def hash(self):
        """Fingerprint deterministic commands when GameEnv builds its manifest."""
        if not self.enabled:
            return self.base.hash
        digest = sha256(repr((self.version, self.base.hash, self.cfg.authority_fraction, self.net)).encode())
        for name, tensor in self.net.state_dict().items():
            digest.update(repr((name, tensor.shape, tensor.dtype)).encode())
            digest.update(bytes(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
        return digest.hexdigest()

    def reset(self, mask):
        self.base.reset(mask)

    def _control_powers(self, deck):
        # DeckSlots keeps the packed A.4 table in (N, channel, grid, coefficient) order.
        grid = deck._controls.unflatten(2, schema.CONTROLS_SHAPE[2:])
        # Use the middle A.2 speed knot and the same centered slope as the trust region.
        mid = len(schema.V_MS) // 2
        around_zero = grid[:, :, DELTA_ZERO - 1:DELTA_ZERO + 2:2, :, mid:mid + 1, :].movedim(-1, 2)
        minus, plus = at_alpha_zero(around_zero[:, self._power_channels, self._power_coeffs]).squeeze(-1).unbind(-1)
        power = (plus - minus) / (2 * DELTA_DX)
        return (power / (1 + power.abs())) * deck.mask.index_select(1, self._power_channels)

    def features(self, slots, state, goal, base_controls):
        """Pack the state, relative Goal, LQR command and design as (N, feature_size)."""
        deck = slots.deck
        attitude = state.rigid[:, 6:10]  # Body FRD to NED, wxyz.
        inverse = torch.cat((attitude[:, :1], -attitude[:, 1:]), -1)
        goal_error = torch.stack((goal[:, messages.GOAL_POS] - state.pos,
                                  goal[:, messages.GOAL_VEL] - state.vel), dim=1)
        pos_error, vel_error = quat_rotate(inverse[:, None], ned_enu(goal_error)).unbind(1)

        # Envelope probes are V_omin and sqrt(V_omin * V_omax), plan-aerodeck §9.1.
        low, middle = slots.trim_speed[:, 0], slots.trim_speed[:, 1]
        descriptors = torch.stack((low / (STALL_MARGIN * SPEED_MAX), middle.square() / (low * SPEED_MAX),
                                   deck.mass / CLASS_MTOW_KG, deck.refs[:, 1] / SPAN_MAX), dim=-1)
        air = torch.stack((state.speed / SPEED_MAX, state.alpha, state.beta), dim=-1)
        # One brain interval at the top model speed sets the position error scale.
        pos_error = (pos_error * (GOAL_HZ / SPEED_MAX)).asinh()
        return torch.cat((air, state.rates, attitude, pos_error, vel_error / SPEED_MAX, base_controls,
                          descriptors, self._control_powers(deck)), dim=-1).nan_to_num(posinf=0.0, neginf=0.0)

    def authority(self, slots):
        """Per-slot physical delta bound in surface radians and throttle units."""
        deck = slots.deck
        # §6.2: the deck uses symmetric surface limits, a presence mask and a throttle axis.
        surfaces = 2 * deck.deflection_max * deck.mask
        throttle = deck._power_interp.axes[1]
        throttle_range = (throttle[-1] - throttle[0]).expand(len(deck), 1)
        return self.cfg.authority_fraction * torch.cat((surfaces, throttle_range), dim=-1)

    def apply_delta(self, slots, base_controls, delta):
        """Apply a normalized policy action and enforce the deck's command limits."""
        # A normalized offset of ±1 uses the full configured residual authority.
        correction = self.authority(slots) * delta.clamp(-1, 1)
        command = self.base._limit_command(slots.deck, base_controls + correction)
        # Preserve every bit of the base command on rows with zero correction.
        return torch.where(correction.ne(0).any(-1, keepdim=True), command, base_controls)

    def act(self, slots, state, goal):
        base_controls = self.base.act(slots, state, goal)
        if not self.enabled:
            return base_controls
        features = self.features(slots, state, goal, base_controls)
        return self.apply_delta(slots, base_controls, self.net(features))

    def _distribution(self, features):
        # Shape and positivity follow from the network output and exp(log_std).
        return Normal(self.net(features), self.log_std.exp(), validate_args=False)

    def sample(self, features):
        distribution = self._distribution(features)
        # randn_like avoids the CUDA synchronization in torch.normal(mean, std).
        with torch.no_grad():
            delta = distribution.mean + torch.randn_like(distribution.mean) * distribution.scale
        return delta, distribution.log_prob(delta).sum(dim=-1)

    def log_prob(self, features, delta):
        return self._distribution(features).log_prob(delta).sum(dim=-1)

    def entropy(self, features=None):
        entropy = (self.log_std + 0.5 * (1 + log(tau))).sum()
        return entropy if features is None else entropy.expand(features.shape[:-1])

    @staticmethod
    def delta_penalty(delta, scale):
        """Return the trainer-scaled mean absolute offset for each sample."""
        return scale * delta.abs().mean(dim=-1)
