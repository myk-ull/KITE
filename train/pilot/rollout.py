"""Device-resident Phase A rollout over the simulator's fixed-wing physics."""

from dataclasses import fields

import torch

from sim.rewards import pilot_reward
from train.ppo import Rollout

from .courses import Courses, physical_events


class PilotBatch:
    def __init__(self, env, ppo, lap_s, rows, *, cuda_graph):
        self.env, self.ppo, self.policy = env, ppo, ppo.policy
        self.body, self.slots, self.base = env.fw, env.slots, env.pilot
        self.cfg = env.cfg
        self.courses = Courses(env, lap_s)
        self.age = torch.zeros(env.n, dtype=torch.long, device=env.device)
        self.delta_scale = torch.zeros((), device=env.device)
        rows = rows.repeat((env.n + len(rows) - 1) // len(rows))[:env.n]
        full = torch.ones_like(self.age, dtype=torch.bool)
        self.slots.assign(rows, full)
        self.reset(full)
        self.flight = self.body.state
        self.graph = None
        if cuda_graph:
            self.graph = self._capture(full)

    def reset(self, mask):
        start, heading, trim = self.courses.reset(mask)
        self.body.reset(mask, start, heading, trim)
        self.base.reset(mask)
        self.age.masked_fill_(mask, 0)

    def _copy_flight(self):
        for field in fields(self.flight):
            getattr(self.flight, field.name).copy_(getattr(self.body.state, field.name))
        self.body.state = self.flight

    def _capture(self, full):
        stream = torch.cuda.Stream(device=self.env.device)
        stream.wait_stream(torch.cuda.current_stream(self.env.device))
        with torch.cuda.stream(stream):
            self.advance()
        torch.cuda.current_stream(self.env.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.outputs = self.advance()
        self.reset(full)
        self._copy_flight()
        return graph

    def advance(self):
        pilot = self.policy.pilot
        clock, rules = self.cfg.clock, self.cfg.rules
        starts = self.age == 0
        old_age = self.age.clone()
        time_left = (self.courses.deadline - self.age) / self.courses.deadline
        goal = self.courses.goal(self.age)
        initial = self.body.state
        critic = self.policy.critic_observation(self.slots, initial, goal, time_left)
        failure = torch.zeros_like(starts)
        captured = torch.zeros_like(starts)
        samples = []
        for _ in range(clock.ticks_per_step):
            live = ~(failure | captured)
            flight = self.body.state
            base = self.base.act(self.slots, flight, goal)
            features = pilot.features(self.slots, flight, goal, base)
            delta, log_prob, _ = self.policy.sample(features)
            samples.append((features, delta, log_prob, live))
            wing = self.body.step(pilot.apply_delta(self.slots, base, delta), live)
            self.age.add_(live)
            physical = physical_events(wing, rules).any(-1)
            failure = failure | (live & physical)
            captured = captured | (live & ~physical & self.courses.captured(wing.pos, goal))

        features, actions, log_prob, live = (torch.stack(values, dim=1) for values in zip(*samples, strict=True))
        observation = {"features": features, "live": live, "critic": critic}
        value = self.ppo.unnormalize_value(self.policy.value(observation))
        reference = self.courses.goal(self.age)
        path, secondary, scale = self.courses.tracking(wing, reference)
        # Nonfinite terminal states are charged the worst possible tracking cost.
        valid = torch.isfinite(path) & torch.isfinite(secondary)
        penalty = pilot.delta_penalty(actions.clamp(-1, 1), self.delta_scale)
        delta = torch.where(live, penalty, 0.0).sum(dim=-1) / (self.age - old_age)
        reward = pilot_reward(path, secondary, self.courses.turn_scale, scale, delta,
                              (old_age, self.age), self.courses.deadline, failure, captured)
        done = failure | captured | (self.age >= self.courses.deadline)
        stats = torch.stack((
            reward, torch.where(valid, path, 0), valid.float(),
            failure.float(), captured.float(), done.float(),
        ), dim=-1)
        self.reset(done)
        self._copy_flight()
        return observation, actions, torch.where(live, log_prob, 0.0).sum(-1), value, reward, done, starts, stats

    def next(self):
        if self.graph is None:
            return self.advance()
        self.graph.replay()
        return self.outputs

    def bootstrap(self):
        time_left = (self.courses.deadline - self.age) / self.courses.deadline
        critic = self.policy.critic_observation(
            self.slots, self.body.state, self.courses.goal(self.age), time_left
        )
        return self.ppo.unnormalize_value(self.policy.value({"critic": critic}))



@torch.no_grad()
def collect(batches, steps, delta_scale):
    """Gather both maps into a single PPO rollout without device-to-host copies."""
    for batch in batches:
        batch.delta_scale.fill_(delta_scale)
    prototype = [batch.next() for batch in batches]

    def allocate(tensor):
        return tensor.new_empty((steps, sum(batch.env.n for batch in batches), *tensor.shape[1:]))

    obs = {key: allocate(value) for key, value in prototype[0][0].items()}
    actions, log_prob, value, reward, done, starts, stats = [allocate(x) for x in prototype[0][1:]]
    for t in range(steps):
        offset = 0
        for i, batch in enumerate(batches):
            sample = prototype[i] if t == 0 else batch.next()
            lane = slice(offset, offset + batch.env.n)
            for key in obs:
                obs[key][t, lane].copy_(sample[0][key])
            for target, source in zip((actions, log_prob, value, reward, done, starts, stats), sample[1:], strict=True):
                target[t, lane].copy_(source)
            offset += batch.env.n
    bootstrap = torch.cat([batch.bootstrap() for batch in batches])
    next_value = torch.cat((value[1:], bootstrap[None]), dim=0).masked_fill(done, 0)
    return Rollout(obs, actions, log_prob, value, reward, next_value, done, starts), stats
