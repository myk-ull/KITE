"""Collect frozen teacher labels and train recurrent imitation brains."""

import torch

from policy.api import observe
from train.ppo import _select

from .actor import compact, stack_tokens, token_step
from .common import SIDES, teachers


@torch.no_grad()
def collect_batch(env, brains, steps, dagger):
    views = env.reset()
    fixed_teachers = teachers()
    memories = [None, None]
    tokens, labels = [[], []], [[], []]
    for _ in range(steps):
        goals = []
        for i, side in enumerate(SIDES):
            batch = observe(views, side)
            teacher, _, _ = fixed_teachers[i].act(batch)
            tokens[i].append(compact(batch))
            labels[i].append(teacher.mode())
            if dagger:
                policy, _, memories[i] = brains[i].act(batch, memories[i])
                goals.append(policy.goal(policy.mode()))
            else:
                goals.append(teacher.goal(teacher.mode()))
        views, _, _, _ = env.step(*goals)
    return [(stack_tokens(rows), torch.stack(actions)) for rows, actions in zip(tokens, labels, strict=True)]


def fit(brain, optimizer, batch, minibatches):
    tokens, actions = batch
    device = actions.device
    order = torch.randperm(actions.shape[1], device=device)

    stats = []
    for indices in order.tensor_split(min(minibatches, len(order))):
        selected = _select(tokens, indices, 1)
        targets = actions.index_select(1, indices)
        memory = None
        losses, entropies = [], []
        for step, target in enumerate(targets.unbind(0)):
            distribution, _, memory = brain.act(token_step(selected, step), memory)
            losses.append((distribution.mode() - target).square().mean())
            with torch.no_grad():
                entropies.append(distribution.entropy().mean())
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        stats.append(torch.stack((loss.detach(), torch.stack(entropies).mean())))
    return torch.stack(stats).mean(0)
