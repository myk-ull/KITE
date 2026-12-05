"""Collect complete recurrent PPO sequences in opponent-grouped simulations."""

from dataclasses import replace
from time import perf_counter

import torch

from contracts.api import messages as msg
from policy.api import observe
from train.ppo import Rollout

from .actor import TOKEN_FIELDS, compact, stack_tokens
from .common import SIDES, episode_columns, summarize
from .residual import PilotMix


class LeagueBatch:
    def __init__(self, env, side, policy, opponents, group_count, reference=None):
        self.env = env
        self.side = side
        self.policy = policy
        self.opponents = opponents
        self.group_count = group_count
        self.tally = None  # train.league.airframe.DesignTally when the airframe policy is on
        self.pilot = PilotMix(
            env.cfg, policy.pilot, reference, active=lambda: env.state.outcome == msg.ONGOING
        )
        env.pilot = self.pilot

    @torch.no_grad()
    def collect(self, steps, shaping, delta_scale, ref_scale):
        env, brain = self.env, self.policy.brain
        groups = self.opponents.assign(env.n, self.group_count, env.device)
        rival = 1 - self.side
        self.pilot.groups = [(opponent.pilot, indices) for opponent, indices in groups if opponent.pilot is not None]
        views = env.reset()
        memory = None
        opponent_memory = [None] * len(groups)
        metrics = torch.zeros((env.n, 2), dtype=torch.int64, device=env.device)
        tokens, actions, features, residuals, log_probs, values, rewards, terminals = ([] for _ in range(8))
        outcomes, episode_masks = [], []
        for _ in range(steps):
            own_tokens = observe(views, SIDES[self.side])
            other = observe(views, SIDES[rival])
            distribution, critic, memory = brain.act(own_tokens, memory)
            action = distribution.sample()
            log_prob = distribution.log_prob(action)
            value = brain.value(critic)
            goal = distribution.goal(action)
            other_goal = torch.empty_like(goal)
            for i, (opponent, indices) in enumerate(groups):
                enemy_dist, _, opponent_memory[i] = opponent.brain.act(other.select(indices), opponent_memory[i])
                other_goal.index_copy_(0, indices, enemy_dist.goal(enemy_dist.mode()))
            goals = (goal, other_goal) if self.side == 0 else (other_goal, goal)
            rows_before = env.slots.row.clone() if self.tally is not None else None
            views, reward, done, info = env.step(*goals, shaping_scale=shaping)
            if self.tally is not None:
                self.tally.record(env.terrain.name, rows_before, done, info)
            reward = reward[:, self.side]
            if self.policy.pilot is not None:
                pilot_inputs, delta, pilot_log_prob, reference_kl, magnitude = self.pilot.drain()
                features.append(pilot_inputs)
                residuals.append(delta)
                # Per-episode budget like the other reward extras (sim/rewards.py): one brain step is
                # ticks_per_step / timeout_tick of an episode.
                fraction = env.cfg.clock.ticks_per_step / env.timeout_tick
                reward = reward - fraction * (delta_scale * magnitude + ref_scale * reference_kl)
                log_prob = log_prob + pilot_log_prob
            metrics[:, 0] += done
            # A learner loss: the rival wins, or the learner crashes / fouls (S20: crashes stay own-side losses).
            own_crash = (msg.CRASH_FW, msg.CRASH_BOTH) if self.side == 0 else (msg.CRASH_QUAD, msg.CRASH_BOTH)
            crashed = (info["outcome"] == own_crash[0]) | (info["outcome"] == own_crash[1])
            metrics[:, 1] += done & ((info["winner"] == (msg.QUAD if rival == 1 else msg.FIXEDWING)) | crashed)
            tokens.append(compact(own_tokens))
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value)
            rewards.append(reward)
            terminals.append(done)
            outcomes.append(episode_columns(env, info))
            episode_masks.append(done)

        # Bootstrapping at this batch boundary uses the last match's state.
        bootstrap = brain.value(observe(views, SIDES[self.side]).critic)
        value = torch.stack(values)
        done = torch.stack(terminals)
        following = torch.cat((value[1:], bootstrap[None]), dim=0).masked_fill(done, 0)
        tokens = stack_tokens(tokens)
        inputs, draws = {"tokens": tokens}, {"goal": torch.stack(actions)}
        if features:
            inputs.update({name: torch.stack([row[name] for row in features]) for name in features[0]})
            draws["residual"] = torch.stack(residuals)
        for opponent, indices in groups:
            games, wins = metrics.index_select(0, indices).sum(0).tolist()
            opponent.games += games
            opponent.wins += wins
        finished = torch.stack(outcomes)[torch.stack(episode_masks)]
        return Rollout(inputs, draws, torch.stack(log_probs), value, torch.stack(rewards), following,
                       done, tokens.episode_start), finished


def merge_rollouts(rows):
    first = rows[0]
    observations = {name: torch.cat([row.observations[name] for row in rows], dim=1)
                    for name in first.observations if name != "tokens"}
    tokens = first.observations["tokens"]
    observations["tokens"] = replace(tokens, **{
        name: torch.cat([getattr(row.observations["tokens"], name) for row in rows], dim=1)
        for name in TOKEN_FIELDS
        if torch.is_tensor(getattr(tokens, name))
    })
    actions = {name: torch.cat([row.actions[name] for row in rows], dim=1) for name in first.actions}
    return Rollout(observations, actions, *(
        torch.cat([getattr(row, field) for row in rows], dim=1)
        for field in ("old_log_prob", "value", "reward", "next_value", "done", "episode_starts")
    ))


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def update_side(batches, optimizer, steps, shaping, delta_scale, ref_scale):
    _sync()
    started = perf_counter()
    rows = [batch.collect(steps, shaping, delta_scale, ref_scale) for batch in batches]
    rollout = merge_rollouts([row[0] for row in rows])
    _sync()
    collected = perf_counter()
    stats = optimizer.update(rollout)
    _sync()
    return {
        "collect_s": collected - started,
        "update_s": perf_counter() - collected,
        "optimizer": {name: float(value) for name, value in stats.items()},
        "mean_reward": float(rollout.reward.mean()),
        "maps": {batch.env.terrain.name: summarize(row[1]) if len(row[1]) else {"episodes": 0}
                 for batch, row in zip(batches, rows, strict=True)},
    }
