"""Airframe policy inside the league: the fixed-wing's geometry is a learned Gaussian trained by policy gradient.

The fixed-wing side gets a second policy alongside its brain: a diagonal Gaussian over the continuous design fields
(normalised trust-box coordinates). Each league update it samples a population of airframes, the surrogate gates
screen them (the same gates as every pool design, plan-aerodeck §8.5), the passing ones become the bank both sides
fly in that update's games, and the distribution moves along the policy gradient of the fixed-wing's own terminal
game payoff (S24: reach +1, tagged -1, own crash -5, timeout 0) measured per airframe (REINFORCE with a mean baseline
in the natural-evolution-strategies parameterisation, Wierstra et al. 2014, NES §3). Designs here are surrogate
designs; only truth-confirmed designs may be called confirmed (train/codesign/handoff.py does that afterwards).
"""

from dataclasses import dataclass, replace
from math import log

import torch

from aerodeck.grammar.design import DESIGN_SPEC, RAW_FIELDS
from aerodeck.runtime.trust import LAYOUT_FAMILIES, layout_ids
from contracts.api import messages as msg
from fixedwing.api import DEFAULT_BANK
from sim.rewards import CRASH_PENALTY, TERMINAL


@dataclass(frozen=True)
class AirframeConfig:
    # OPEN: designs sampled per league update.
    population: int = 32
    # OPEN: initial per-field std in trust-box widths.
    sigma: float = 0.05
    # OPEN: NES learning rates for the mean and log-std (Wierstra et al. 2014 use eta_mu = 1, eta_sigma ~ 0.1-0.2
    # for separable NES; the mean rate is smaller here because each fitness is a noisy game estimate).
    lr_mean: float = 1.0
    lr_log_sigma: float = 0.1
    # OPEN: finished games a design needs before its fitness enters the gradient.
    min_games: int = 8


class DesignTally:
    """Per pool row: finished games and summed fixed-wing terminal payoff, filled during collection."""

    def __init__(self):
        self.games = {}
        self.payoff = {}

    def reset(self):
        self.games.clear()
        self.payoff.clear()

    @torch.no_grad()
    def record(self, name, rows, done, info):
        if not bool(done.any()):
            return
        outcome = info["outcome"][done]
        payoff = torch.zeros_like(outcome, dtype=torch.float32)
        for code, (fixedwing, _) in TERMINAL.items():
            payoff = torch.where(outcome == code, fixedwing, payoff)
        own = info["events"][done][:, [msg.EV_FW_GROUND, msg.EV_FW_STRUCTURAL, msg.EV_FW_MODEL_EXIT,
                                        msg.EV_FW_BAND, msg.EV_TRIPWIRE]].any(-1)
        payoff = torch.where(own, CRASH_PENALTY, payoff)
        size = int(rows.max()) + 1
        games = self.games.setdefault(name, torch.zeros(0, device=rows.device))
        total = self.payoff.setdefault(name, torch.zeros(0, device=rows.device))
        if len(games) < size:
            games = torch.cat((games, games.new_zeros(size - len(games))))
            total = torch.cat((total, total.new_zeros(size - len(total))))
        games.index_add_(0, rows[done], torch.ones_like(payoff))
        total.index_add_(0, rows[done], payoff)
        self.games[name], self.payoff[name] = games, total


class AirframePolicy:
    def __init__(self, resources, cfg, *, start_row, device, seed):
        self.cfg = cfg
        self.resources = resources
        for _, pool, _ in resources:
            pool.cfg = replace(pool.cfg, allow_surrogate_decks=True)
        trust = resources[0][1].builder.trust_region
        lo, hi = torch.tensor(trust.bounds, device=device, dtype=torch.float32).unbind(-1)
        self.lo, self.width = lo, (hi - lo).clamp_min(1e-12)
        bank = torch.load(DEFAULT_BANK, weights_only=True, map_location="cpu")
        if tuple(bank["raw_fields"]) != tuple(RAW_FIELDS):
            raise ValueError("training bank order differs from the raw design grammar")
        self.template = bank["raw"][start_row].to(device=device, dtype=torch.float32)
        self.layout = LAYOUT_FAMILIES[int(layout_ids(self.template[None])[0])]
        # Continuous geometry fields only: catalogued parts, foils and mission fields stay as the template's, and an
        # absent surface stays absent (same rule as train/codesign/search.py).
        mutable = torch.tensor([f.kind == "continuous" and f.group not in ("airfoils", "mission") for f in DESIGN_SPEC],
                               device=device)
        absent = torch.tensor([(f.name == "second_area_ratio" or (f.name.endswith("_chord") and f.group == "controls"))
                               for f in DESIGN_SPEC], device=device) & (self.template == 0)
        self.fields = torch.nonzero(mutable & ~absent & (hi > lo)).flatten()
        self.mean = ((self.template - lo) / self.width)[self.fields].clamp(0, 1)
        self.log_sigma = torch.full_like(self.mean, log(cfg.sigma))
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.tally = DesignTally()
        self.samples = None

    def _raw(self, z):
        raw = self.template.expand(len(z), -1).clone()
        raw[:, self.fields] = self.lo[self.fields] + self.width[self.fields] * z.clamp(0, 1)
        return raw

    def mean_raw(self):
        return self._raw(self.mean[None])[0]

    @torch.no_grad()
    def propose(self):
        """Sample the population, gate it on every map, and make the passing designs the bank for this update."""
        noise = torch.randn((self.cfg.population, len(self.fields)), device=self.mean.device,
                            generator=self.generator)
        sigma = self.log_sigma.exp()
        z = torch.cat((self.mean[None], self.mean + noise * sigma))  # row 0: the current mean design
        z, repaired = self._repair_balance(z)
        noise = (z[1:] - self.mean) / sigma  # the gradient uses the design actually flown
        raw = self._raw(z)
        rows, passed = [], torch.ones(len(raw), dtype=torch.bool, device=raw.device)
        for _, pool, _ in self.resources:
            r, flags = pool.register(raw)
            rows.append(r)
            passed &= flags.all(-1)
        if not bool(passed.any()):
            return {"passed": 0, "submitted": len(raw), "repaired": repaired}
        for (_, pool, _), r in zip(self.resources, rows, strict=True):
            pool.set_bank(r[passed])
        # Index 0 is the current mean design (flown, not part of the gradient).
        self.samples = dict(noise=noise, passed=passed[1:], rows=[r[1:] for r in rows], mean_rows=[r[:1] for r in rows],
                            mean_passed=bool(passed[0]))
        self.tally.reset()
        return {"passed": int(passed.sum()), "submitted": len(raw), "mean_passed": bool(passed[0]),
                "repaired": repaired}

    # Wing fore-aft moves tried when only the balance gate fails, in trust-box widths (OPEN; nearest first).
    REPAIR_STEPS = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16)

    @torch.no_grad()
    def _repair_balance(self, z):
        """Rebalance designs that fail only `balance_ok` by moving the wing fore/aft, as a designer would.

        The battery must sit inside its bay at the design's target static margin (aerodeck/analytic/mass.py).
        Geometry changes move the neutral point and the centre of gravity, so a design can need a battery position
        beyond the bay. Each such design is retried with the wing moved by each step in both directions; the
        smallest move that passes ALL gates on every map is kept. No gate is relaxed.
        """
        from fixedwing.api import GATE_NAMES

        wing = torch.nonzero(self.fields == RAW_FIELDS.index("wing_x")).flatten()
        if not len(wing):
            return z, 0
        j = int(wing[0])
        balance = GATE_NAMES.index("balance_ok")
        others = [i for i in range(len(GATE_NAMES)) if i != balance]
        ok = torch.ones(len(z), dtype=torch.bool, device=z.device)
        only_balance = torch.zeros_like(ok)
        for _, pool, _ in self.resources:
            _, flags = pool.register(self._raw(z))
            ok &= flags.all(-1)
            only_balance |= ~flags[:, balance] & flags[:, others].all(-1)
        targets = torch.nonzero(~ok & only_balance).flatten()
        if not len(targets):
            return z, 0
        steps = torch.tensor([s * d for s in self.REPAIR_STEPS for d in (-1, 1)], device=z.device)
        trial = z[targets].repeat_interleave(len(steps), 0)
        trial[:, j] = (trial[:, j] + steps.repeat(len(targets))).clamp(0, 1)
        good = torch.ones(len(trial), dtype=torch.bool, device=z.device)
        for _, pool, _ in self.resources:
            _, flags = pool.register(self._raw(trial))
            good &= flags.all(-1)
        good = good.view(len(targets), len(steps))
        fixed = 0
        for row, target in enumerate(targets.tolist()):
            choices = torch.nonzero(good[row]).flatten()
            if len(choices):
                z[target] = trial[row * len(steps) + int(choices[0])]  # steps are ordered smallest move first
                fixed += 1
        return z, fixed

    @torch.no_grad()
    def update(self):
        if self.samples is None:
            return {"skipped": "no passing designs"}
        s, cfg = self.samples, self.cfg
        games = torch.zeros(len(s["noise"]), device=self.mean.device)
        payoff = torch.zeros_like(games)
        for (name, _, _), rows in zip(self.resources, s["rows"], strict=True):
            g, p = self.tally.games.get(name), self.tally.payoff.get(name)
            if g is None:
                continue
            valid = s["passed"] & (rows >= 0) & (rows < len(g))
            index = rows.clamp(0, max(len(g) - 1, 0))
            games += torch.where(valid, g[index], 0.0)
            payoff += torch.where(valid, p[index], 0.0)
        mean_games, mean_payoff = 0.0, 0.0
        for (name, _, _), rows in zip(self.resources, s["mean_rows"], strict=True):
            g, p = self.tally.games.get(name), self.tally.payoff.get(name)
            if g is not None and s["mean_passed"] and int(rows[0]) < len(g):
                mean_games += float(g[rows[0]])
                mean_payoff += float(p[rows[0]])
        scored = games >= cfg.min_games
        record = {"scored": int(scored.sum()), "games": float(games.sum()),
                  "mean_design_payoff": mean_payoff / mean_games if mean_games else None}
        if int(scored.sum()) < 4:
            record["skipped"] = "too few scored designs"
            return record
        fitness = payoff[scored] / games[scored]
        # Rank-based utilities (NES fitness shaping, Wierstra et al. 2014 §3.1): robust to the payoff's heavy tail.
        ranks = fitness.argsort().argsort().float()
        utility = ranks / (len(ranks) - 1) - 0.5
        eps = s["noise"][scored]
        sigma = self.log_sigma.exp()
        grad_mean = (utility[:, None] * eps).mean(0)
        grad_log_sigma = (utility[:, None] * (eps.square() - 1)).mean(0)
        self.mean = (self.mean + cfg.lr_mean * sigma * grad_mean).clamp(0, 1)
        self.log_sigma = self.log_sigma + cfg.lr_log_sigma * grad_log_sigma
        record.update(fitness_mean=float(fitness.mean()), fitness_best=float(fitness.max()),
                      sigma_mean=float(self.log_sigma.exp().mean()),
                      step_norm=float((cfg.lr_mean * sigma * grad_mean).norm()))
        return record

    def describe(self):
        raw = self.mean_raw()
        named = {RAW_FIELDS[i]: float(raw[i]) for i in self.fields.tolist()}
        return {"layout": self.layout, "mean_raw": raw.tolist(), "fields": named}
