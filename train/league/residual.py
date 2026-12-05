"""Enable Phase A residuals only after their paired pilot evaluation passes."""

import json
from pathlib import Path

import torch
from torch.distributions import Normal, kl_divergence

from fixedwing.api import LQRPilot

from .common import MAPS


def qualify(checkpoint, reports):
    if checkpoint is None or reports is None:
        return False, "no paired Phase A checkpoint and reports supplied"
    checkpoint = Path(checkpoint)
    maps = {}
    for name in MAPS:
        path = Path(reports) / f"{name}.json"
        if not checkpoint.is_file() or not path.is_file():
            return False, f"missing Phase A checkpoint or {name} report"
        report = json.loads(path.read_text())
        if Path(report["checkpoint"]).name != checkpoint.name:
            return False, f"{name} report identifies a different checkpoint"
        metrics = [report["runs"][key]["overall"]["combined"] for key in ("lqr", "residual")]
        maps[name] = {
            "terminations": [row["physical_terminations"] for row in metrics],
            "position_p95_m": [row["position_m_p50_p95"][1] for row in metrics],
        }
    accepted = (
        all(lqr >= residual for lqr, residual in (row["terminations"] for row in maps.values()))
        and any(lqr > residual for lqr, residual in (row["terminations"] for row in maps.values()))
        and all(lqr > residual for lqr, residual in (row["position_p95_m"] for row in maps.values()))
    )
    return accepted, maps


class PilotMix:
    """Reuse the tuned LQR and replay selected frozen residuals on grouped lanes."""

    version = "league-residual"

    def __init__(self, cfg, pilot=None, reference=None, active=None):
        self.base = LQRPilot(cfg.pilot, max_load=cfg.rules.max_load)
        self.pilot = pilot
        self.reference = reference
        self.active = active
        self.groups = []
        self.samples = []

    @property
    def hash(self):
        if self.pilot is not None:
            return self.pilot.hash
        if not self.groups:
            return self.base.hash
        from hashlib import sha256

        return sha256("".join(model.hash for model, _ in self.groups).encode()).hexdigest()

    def reset(self, mask):
        self.base.reset(mask)

    def act(self, slots, state, goal):
        control = self.base.act(slots, state, goal)
        if self.pilot is not None:
            features = self.pilot.features(slots, state, goal, control)
            delta, log_prob = self.pilot.sample(features)
            live = self.active()
            reference = Normal(self.reference.net(features), self.reference.log_std.exp(), validate_args=False)
            current = Normal(self.pilot.net(features), self.pilot.log_std.exp(), validate_args=False)
            kl = kl_divergence(current, reference).sum(-1)
            self.samples.append((features, delta, log_prob, live, kl))
            return self.pilot.apply_delta(slots, control, delta)

        if not self.groups:
            return control
        model = self.groups[0][0]
        features = model.features(slots, state, goal, control)
        # Each frozen residual applies its own authority (snapshots can sit at different widen stages).
        correction = torch.zeros_like(control)
        for residual, lanes in self.groups:
            delta = residual.net(features.index_select(0, lanes)).clamp(-1, 1)
            correction.index_copy_(0, lanes, residual.authority(slots).index_select(0, lanes) * delta)
        command = model.base._limit_command(slots.deck, control + correction)
        return torch.where(correction.ne(0).any(-1, keepdim=True), command, control)

    def drain(self):
        features, delta, log_prob, live, kl = (
            torch.stack(items, dim=1) for items in zip(*self.samples, strict=True)
        )
        self.samples.clear()
        log_prob = torch.where(live, log_prob, 0).sum(-1)
        kl = torch.where(live, kl, 0).sum(-1)
        delta_abs = torch.where(live, delta.abs().mean(-1), 0).mean(-1)
        return dict(features=features, live=live), delta, log_prob, kl, delta_abs
