"""Recurrent actor trunks, guarded Goals and centralized value heads."""

from dataclasses import dataclass
from math import isfinite, log

import torch
from torch import nn
from torch.nn import functional as F

from contracts.api import QUAD_GOAL_SPEED_MPS, RoomConfig, goal_guard

from .observe import DEFAULT_TERRAIN_SAMPLES, SIDE_NAMES, Tokens, feature_sizes, rotate_z


@dataclass(frozen=True)
class BrainConfig:
    d_model: int = 192  # OPEN: no source. Shared trunk width for the first rollout.
    depth: int = 2  # OPEN: no source. Shared trunk depth.
    heads: int = 4  # OPEN: no source. Transformer attention head count.
    initial_log_std: float = 0.0  # OPEN: no source. Initial Gaussian exploration in latent units.
    context: int = 32  # P3 and plan-policy §3, 3.2 s at 10 Hz.
    terrain_samples: int = DEFAULT_TERRAIN_SAMPLES  # plan-policy §2.2, match the configured terrain fan.

    def __post_init__(self):
        if min(self.d_model, self.depth, self.heads, self.context, self.terrain_samples) < 1:
            raise ValueError("brain dimensions and context must be positive")
        if self.d_model % self.heads or not isfinite(self.initial_log_std):
            raise ValueError("head count must divide d_model and initial log std must be finite")


def unit(vector, fallback=None):
    norm = vector.norm(dim=-1, keepdim=True)
    normal = vector / torch.where(norm > 0, norm, 1)
    return normal if fallback is None else torch.where(norm > 0, normal, fallback)


def _radial_tanh(vector):
    radius = vector.norm(dim=-1, keepdim=True)
    safe = torch.where(radius > 0, radius, 1)
    return vector * torch.where(radius > 0, safe.tanh() / safe, 1)


def inverse_radial_tanh(vector):
    radius = vector.norm(dim=-1, keepdim=True)
    # Keep atanh inside its mathematical domain, including deterministic commands at the bound.
    last_inside = torch.nextafter(torch.ones_like(radius), torch.zeros_like(radius))
    return unit(vector) * radius.minimum(last_inside).atanh()


def _log_tanh_derivative(x):
    abs_x = x.abs()
    return 2 * (log(2) - abs_x - F.softplus(-2 * abs_x))


def _log_det(actions, side):
    radius = actions[..., :3].norm(dim=-1)
    safe = torch.where(radius > 0, radius, 1)
    log_tangential = torch.where(radius > 0, safe.tanh().log() - safe.log(), 0.0)
    # A radial 3-D tanh has a radial derivative and two tangential derivatives.
    correction = _log_tanh_derivative(radius) + 2 * log_tangential
    if side == "fixedwing":
        correction = correction + _log_tanh_derivative(actions[..., 3])
    return correction


@dataclass(frozen=True)
class GoalTransform:
    side: str
    position: torch.Tensor
    heading: torch.Tensor
    speed_min: torch.Tensor | None
    speed_max: torch.Tensor | None
    dt: float
    room: RoomConfig

    @classmethod
    def from_tokens(cls, tokens):
        return cls(
            tokens.side, tokens.position, tokens.heading, tokens.speed_min, tokens.speed_max,
            tokens.goal_dt_s, tokens.room,
        )

    def goal(self, actions):
        vector = rotate_z(_radial_tanh(actions[..., :3]), self.heading)
        if self.side == "quad":
            requested = torch.cat((self.position, vector * QUAD_GOAL_SPEED_MPS), -1)
            return goal_guard(requested, self.position, self.dt, self.room)
        position = self.position + vector * (self.speed_max * self.dt)[..., None]
        speed = torch.lerp(self.speed_min, self.speed_max, 0.5 * (actions[..., 3].tanh() + 1))
        forward = torch.stack((self.heading.cos(), self.heading.sin(), torch.zeros_like(self.heading)), -1)
        velocity = speed[..., None] * unit(vector, forward)
        return torch.cat((position, velocity), -1)


class ActionDistribution:
    """Diagonal Gaussian draws stored in pre-tanh coordinates for PPO.

    goal applies the bounded transform. log_prob and entropy are in normalized
    squashed action coordinates, before environment scaling and Goal guarding.
    """

    def __init__(self, mean, log_std, transform):
        self.mean = mean
        self.log_std = log_std
        self.transform = transform

    def rsample(self):
        return self.mean + self.log_std.exp() * torch.randn_like(self.mean)

    @torch.no_grad()
    def sample(self):
        return self.rsample()

    def mode(self):
        """Use the Gaussian mean as the deterministic latent action."""
        return self.mean

    def goal(self, actions):
        return self.transform.goal(actions)

    def log_prob(self, actions):
        normal = torch.distributions.Normal(self.mean, self.log_std.exp(), validate_args=False)
        return normal.log_prob(actions).sum(-1) - _log_det(actions, self.transform.side)

    def entropy(self):
        # Pathwise estimate of H(squash(Z)) = H(Z) + E[log |J_squash(Z)|].
        normal = torch.distributions.Normal(self.mean, self.log_std.exp(), validate_args=False)
        return normal.entropy().sum(-1) + _log_det(self.rsample(), self.transform.side)


@dataclass(frozen=True)
class GRUMemory:
    hidden: torch.Tensor  # (N, layers, d_model)
    ticks: torch.Tensor  # (N,)

    def select(self, index):
        return GRUMemory(self.hidden[index], self.ticks[index])

    def detach(self):
        return GRUMemory(self.hidden.detach(), self.ticks)

    def reset(self, mask):
        return GRUMemory(torch.where(mask[:, None, None], 0, self.hidden), torch.where(mask, 0, self.ticks))


@dataclass(frozen=True)
class TransformerMemory:
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]  # (N, heads, time, head_size)
    valid: torch.Tensor  # (N, time)

    def select(self, index):
        return TransformerMemory(tuple((k[index], v[index]) for k, v in self.layers), self.valid[index])

    def detach(self):
        return TransformerMemory(tuple((k.detach(), v.detach()) for k, v in self.layers), self.valid)

    def reset(self, mask):
        return TransformerMemory(self.layers, self.valid & ~mask[:, None])


class Brain(nn.Module):
    """Each model owns one side's actor and its own centralized critic."""

    def __init__(self, side, cfg=BrainConfig()):
        super().__init__()
        if side not in SIDE_NAMES:
            raise ValueError(f"unknown policy side {side!r}")
        self.side, self.cfg = side, cfg
        tick, static, critic = feature_sizes(side, cfg.terrain_samples)
        width = cfg.d_model
        self.tick_projection = nn.Linear(tick, width)
        self.static_projection = nn.Linear(static, width)
        actions = 4 if side == "fixedwing" else 3
        self.action_head = nn.Linear(width, actions)
        self.log_std = nn.Parameter(torch.full((actions,), cfg.initial_log_std, dtype=torch.float32))
        self.value_head = nn.Sequential(
            nn.Linear(critic, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1),
        )

    def act(self, tokens: Tokens, memory=None):
        """Return the latent distribution, optional critic input, and next memory."""
        if tokens.side != self.side:
            raise ValueError(f"{self.side} brain received {tokens.side} tokens")
        tick, static = self.tick_projection(tokens.tick), self.static_projection(tokens.static)
        hidden, memory = self._step(tick, static, tokens.episode_start, memory)
        dist = ActionDistribution(self.action_head(hidden), self.log_std, GoalTransform.from_tokens(tokens))
        return dist, tokens.critic, memory

    def value(self, value_input):
        if value_input is None:
            raise ValueError("critic values require simulator truth")
        return self.value_head(value_input).squeeze(-1)

    def evaluate(self, tokens, actions, memory=None):
        """Score stored PPO latents against the same pre-action memory."""
        dist, value_input, _ = self.act(tokens, memory)
        return dist.log_prob(actions), dist.entropy(), self.value(value_input)


class GRUBrain(Brain):
    kind = "gru"

    def __init__(self, side, cfg=BrainConfig()):
        super().__init__(side, cfg)
        self.trunk = nn.GRU(cfg.d_model, cfg.d_model, cfg.depth, batch_first=True)

    def _step(self, tick, static, episode_start, memory):
        seed = static[:, None].expand(-1, self.cfg.depth, -1)
        if memory is None:
            hidden, ticks = seed, torch.zeros_like(episode_start, dtype=torch.long)
        else:
            # P3's context is a 32-tick recurrent segment; each segment starts
            # from the static token. Reset lanes start their segment independently.
            start = episode_start | (memory.ticks >= self.cfg.context) | (memory.ticks == 0)
            hidden = torch.where(start[:, None, None], seed, memory.hidden)
            ticks = torch.where(start, 0, memory.ticks)
        output, next_hidden = self.trunk(tick[:, None], hidden.transpose(0, 1).contiguous())
        return output[:, 0], GRUMemory(next_hidden.transpose(0, 1), ticks + 1)


class _AttentionLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width, self.heads = cfg.d_model, cfg.heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.mix = nn.Linear(width, width)
        self.relative_bias = nn.Parameter(torch.zeros(cfg.heads, cfg.context + 1))
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),  # Transformer FFN ratio, Vaswani et al. §3.3.
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, current, static, past, valid, retained):
        x = torch.stack((static, current), 1)
        packed = self.qkv(self.norm(x)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        q, k, v = packed.unbind(0)
        tick_k, tick_v = k[:, :, 1:], v[:, :, 1:]
        if past is not None:
            tick_k = torch.cat((past[0], tick_k), dim=2)
            tick_v = torch.cat((past[1], tick_v), dim=2)
        keys = torch.cat((k[:, :, :1], tick_k), dim=2)
        values = torch.cat((v[:, :, :1], tick_v), dim=2)
        sequence_bias = torch.cat((self.relative_bias[:, -1:], self.relative_bias[:, :tick_k.shape[2]].flip(-1)), -1)
        bias = sequence_bias[None, :, None, :].to(q.dtype).masked_fill(~valid[:, None, None, :], -torch.inf)
        attended = F.scaled_dot_product_attention(q[:, :, 1:], keys, values, attn_mask=bias)
        # The static token comes first, so its attention sees only its own value.
        pair = torch.cat((v[:, :, :1], attended), 2).transpose(1, 2).flatten(2)
        x = x + self.mix(pair)
        x = x + self.feed_forward(x)
        return x[:, 1], x[:, 0], (tick_k[:, :, retained:], tick_v[:, :, retained:])


class TransformerBrain(Brain):
    kind = "transformer"

    def __init__(self, side, cfg=BrainConfig()):
        super().__init__(side, cfg)
        self.trunk = nn.ModuleList(_AttentionLayer(cfg) for _ in range(cfg.depth))
        self.output_norm = nn.LayerNorm(cfg.d_model)

    def _step(self, tick, static, episode_start, memory):
        fresh = torch.ones_like(episode_start[:, None])
        if memory is None:
            past = (None,) * len(self.trunk)
            tick_valid = fresh
        else:
            past = memory.layers
            tick_valid = torch.cat((memory.valid & ~episode_start[:, None], fresh), -1)
        valid = torch.cat((fresh, tick_valid), -1)
        # The next query may read up to context - 1 earlier ticks and the static token.
        drop = max(tick_valid.shape[-1] - (self.cfg.context - 1), 0)
        cache = []
        for layer, previous in zip(self.trunk, past, strict=True):
            tick, static, retained = layer(tick, static, previous, valid, drop)
            cache.append(retained)
        return self.output_norm(tick), TransformerMemory(tuple(cache), tick_valid[:, drop:])
