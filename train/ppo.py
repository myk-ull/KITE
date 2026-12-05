"""Device-resident PPO over complete time-major environment sequences."""

import copy
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Protocol

import torch
from torch import Tensor, nn


class Policy(Protocol):
    """Actor and critic interface shared by feedforward and recurrent policies.

    Set recurrent = True to replay in time order. For recurrent policies
    log_prob scores one batched step and returns the next actor state.
    Honor episode_start before scoring an observation. Feedforward policies
    score a full time-major batch in a single call. In both cases log_prob
    and entropy are joint across action dimensions. The critic can consume
    asymmetric inputs carried separately in the observation tree.

    State tensors are environment-major. Observations, actions and state
    can use dictionaries, tuples and dataclasses with device tensor fields.
    """

    def sample(self, observation, state) -> tuple[Any, Tensor, Any]: ...
    def log_prob(self, observation, action, state, episode_start) -> Tensor | tuple[Tensor, Any]: ...
    def entropy(self, observation, state, episode_start) -> Tensor: ...
    def value(self, observation, state, episode_start) -> Tensor: ...


@dataclass(frozen=True)
class PPOConfig:
    # Schulman et al. 2017, PPO, §6.1 and Table 3 (MuJoCo).
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    learning_rate: float = 3e-4
    # OPEN: no source. Phase A optimiser settings, replaceable by the caller.
    epochs: int = 4
    minibatches: int = 8
    value_weight: float = 0.5
    entropy_weight: float = 0.0
    max_grad_norm: float = 0.5
    normalize_returns: bool = False
    # Early stop an update once the approximate KL to the rollout policy exceeds 1.5 x this (OpenAI Spinning Up PPO,
    # default target_kl 0.01). None keeps the fixed epoch count (phase A behaviour).
    target_kl: float | None = None

    def __post_init__(self):
        if not (0 < self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("gamma and GAE lambda must be discount factors")
        if min(self.epochs, self.minibatches) < 1:
            raise ValueError("PPO needs at least one epoch and minibatch")


@dataclass
class Rollout:
    observations: Any
    actions: Any
    old_log_prob: Tensor
    value: Tensor
    reward: Tensor
    next_value: Tensor
    done: Tensor
    episode_starts: Tensor
    initial_state: Any = None
    valid: Tensor | None = None


@torch.no_grad()
def gae(rollout: Rollout, cfg: PPOConfig):
    """next_value is zero on termination, or the final-state value on truncation."""
    advantage = torch.empty_like(rollout.reward)
    previous = torch.zeros_like(rollout.reward[0])
    residual = rollout.reward + cfg.gamma * rollout.next_value - rollout.value
    for t in reversed(range(len(advantage))):
        previous = residual[t] + cfg.gamma * cfg.gae_lambda * (~rollout.done[t]) * previous
        if rollout.valid is not None:
            previous = torch.where(rollout.valid[t], previous, 0)
        advantage[t] = previous
    return advantage, advantage + rollout.value


def _map_tensors(tree, transform):
    if torch.is_tensor(tree):
        return transform(tree)
    if isinstance(tree, dict):
        return {key: _map_tensors(value, transform) for key, value in tree.items()}
    if isinstance(tree, tuple):
        values = [_map_tensors(value, transform) for value in tree]
        return type(tree)(*values) if hasattr(tree, "_fields") else tuple(values)
    if is_dataclass(tree):
        return replace(tree, **{
            field.name: _map_tensors(getattr(tree, field.name), transform) for field in fields(tree) if field.init
        })
    return tree


def _select(tree, indices, dim):
    return _map_tensors(tree, lambda tensor: tensor.index_select(dim, indices))


def _mean(value, valid):
    return torch.where(valid, value, 0.0).sum() / valid.sum().clamp_min(1)


class ReturnNormalizer(nn.Module):
    """Running PopArt statistics. Rollout values and GAE stay in reward units."""

    def __init__(self, reference):
        super().__init__()
        self.register_buffer("mean", reference.new_zeros(()))
        self.register_buffer("std", reference.new_ones(()))
        self.register_buffer("count", reference.new_zeros(()))
        self.register_buffer("moment", reference.new_zeros(()))

    @torch.no_grad()
    def update(self, returns, valid, rescale_output):
        count = valid.sum()
        total = self.count + count
        mean = _mean(returns, valid)
        difference = mean - self.mean
        next_mean = self.mean + difference * count / total.clamp_min(1)
        moment = self.moment + torch.where(valid, (returns - mean).square(), 0.0).sum()
        moment = moment + difference.square() * self.count * count / total.clamp_min(1)
        std = (moment / total.clamp_min(1)).sqrt()
        std = torch.where(std > torch.finfo(std.dtype).eps, std, 1.0)
        rescale_output(self.std / std, (self.mean - next_mean) / std)
        self.mean.copy_(next_mean)
        self.std.copy_(std)
        self.count.copy_(total)
        self.moment.copy_(moment)


class PPO:
    def __init__(self, policy: nn.Module, cfg=PPOConfig(), optimizer=None):
        self.policy = policy
        self.cfg = cfg
        parameters = tuple(policy.parameters())
        self.return_stats = ReturnNormalizer(parameters[0].detach()) if cfg.normalize_returns else None
        self.optimizer = optimizer if optimizer is not None else torch.optim.Adam(
            parameters, lr=cfg.learning_rate, fused=all(parameter.is_cuda for parameter in parameters)
        )

    def unnormalize_value(self, value):
        """Convert a policy value to the units required by Rollout and GAE."""
        if self.return_stats is None:
            return value
        return value * self.return_stats.std + self.return_stats.mean

    def _evaluate(self, obs, actions, state, starts):
        if not getattr(self.policy, "recurrent", False):
            log_prob = self.policy.log_prob(obs, actions, state, starts)
            return log_prob, self.policy.entropy(obs, state, starts), self.policy.value(obs, state, starts)

        scores = []
        for t, start in enumerate(starts.unbind(0)):
            observation = _map_tensors(obs, lambda tensor: tensor[t])
            action = _map_tensors(actions, lambda tensor: tensor[t])
            log_prob, next_state = self.policy.log_prob(observation, action, state, start)
            entropy = self.policy.entropy(observation, state, start)
            value = self.policy.value(observation, state, start)
            scores.append((log_prob, entropy, value))
            state = next_state
        return tuple(torch.stack(values) for values in zip(*scores, strict=True))

    # OPEN: halvings tried before a minibatch step is abandoned (2^-20 ~ 1e-6 of the base step).
    MAX_BACKTRACKS = 20

    def _provisional_step(self, obs, actions, state, starts, old_log_prob, include, budget):
        """Take one Adam step whose post-step KL to the behaviour policy is within budget; None if none is.

        The accepted step-size scale persists across updates (self.step_scale) so later updates start near the size
        the trust region allows, and grows back toward the configured learning rate when steps are far inside it.
        """
        if not hasattr(self, "step_scale"):
            self.step_scale = 1.0
            self.base_lrs = [group["lr"] for group in self.optimizer.param_groups]
        parameters = [p for group in self.optimizer.param_groups for p in group["params"]]
        saved_params = [p.detach().clone() for p in parameters]
        saved_state = copy.deepcopy(self.optimizer.state_dict())
        for attempt in range(self.MAX_BACKTRACKS + 1):
            for group, base in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
                group["lr"] = base * self.step_scale
            self.optimizer.step()
            with torch.no_grad():
                new_log_prob, _, _ = self._evaluate(obs, actions, state, starts)
                log_ratio = new_log_prob - old_log_prob
                kl = _mean(log_ratio.exp() - 1 - log_ratio, include)
            if bool(torch.isfinite(kl)) and float(kl) <= budget:
                if attempt == 0 and float(kl) < 0.25 * budget:
                    self.step_scale = min(1.0, self.step_scale * 2)
                return kl
            with torch.no_grad():
                for p, saved in zip(parameters, saved_params, strict=True):
                    p.copy_(saved)
            self.optimizer.load_state_dict(saved_state)
            self.step_scale *= 0.5
        return None

    def update(self, rollout: Rollout):
        """Optimise one rollout. Returned metrics stay on the rollout device."""
        cfg = self.cfg
        advantage, returns = gae(rollout, cfg)
        valid = torch.ones_like(rollout.done) if rollout.valid is None else rollout.valid
        if self.return_stats is not None:
            self.return_stats.update(returns, valid, self.policy.rescale_value_output)
            returns = (returns - self.return_stats.mean) / self.return_stats.std
        centered = advantage - _mean(advantage, valid)
        advantage = centered / _mean(centered.square(), valid).sqrt().clamp_min(torch.finfo(centered.dtype).eps)
        stats = torch.zeros(5, device=advantage.device)
        n = advantage.shape[1]
        steps, stop = 0, False
        for _ in range(cfg.epochs):
            if stop:
                break
            lane_order = torch.randperm(n, device=advantage.device)
            for indices in lane_order.tensor_split(min(cfg.minibatches, n)):
                obs = _select(rollout.observations, indices, 1)
                actions = _select(rollout.actions, indices, 1)
                state = _select(rollout.initial_state, indices, 0)
                starts = rollout.episode_starts.index_select(1, indices)
                include = valid.index_select(1, indices)
                target = returns.index_select(1, indices)
                weights = advantage.index_select(1, indices)
                new_log_prob, entropy, value = self._evaluate(obs, actions, state, starts)
                log_ratio = new_log_prob - rollout.old_log_prob.index_select(1, indices)
                ratio = log_ratio.exp()
                if cfg.target_kl is not None and steps > 0:
                    with torch.no_grad():
                        drift = float(_mean((ratio - 1) - log_ratio, include))
                    if drift > 1.5 * cfg.target_kl:
                        stop = True
                        break
                clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
                actor = -_mean(torch.minimum(ratio * weights, clipped * weights), include)
                critic = 0.5 * _mean((value - target).square(), include)
                entropy = _mean(entropy, include)
                loss = actor + cfg.value_weight * critic - cfg.entropy_weight * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad = nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                if cfg.target_kl is None:
                    self.optimizer.step()
                    with torch.no_grad():
                        kl = _mean((ratio - 1) - log_ratio, include)
                else:
                    # Trust region enforced on the step itself (train/league/residual_collapse.md): the pre-step check
                    # above cannot see the step about to be taken, and one Adam step moved the narrow fixed-wing
                    # Goal policy 14.85 nats against a 0.045 budget. Each step is provisional: re-score the candidate
                    # on this minibatch; over budget -> restore weights and Adam state, halve the step, retry.
                    kl = self._provisional_step(obs, actions, state, starts, rollout.old_log_prob.index_select(1, indices),
                                                include, 1.5 * cfg.target_kl)
                    if kl is None:
                        stop = True
                        break
                with torch.no_grad():
                    stats += torch.stack((actor.detach(), critic.detach(), entropy.detach(), kl, grad))
                steps += 1
        result = dict(zip(
            ("policy_loss", "value_loss", "entropy", "approx_kl", "grad_norm"),
            stats / max(steps, 1),
            strict=True,
        ))
        result["optimizer_steps"] = torch.tensor(float(steps), device=advantage.device)
        return result
