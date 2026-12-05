"""Train both imitation brains and advance the recurrent PPO league past G3."""

import argparse
from math import log, sqrt
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import torch

from policy.api import GRUBrain, load, save
from sim.api import SIM_VERSION
from train.evals.panel import paired_eval
from train.pilot.model import load_pilot
from train.ppo import PPOConfig

from .actor import LeaguePPO, LeaguePolicy
from .common import MAPS, SIDES, append_json, atomic_json, load_pool, make_env, map_config, split_bank, teachers
from .exchange import publish
from .imitation import collect_batch, fit
from .opponents import Opponents, freeze
from .residual import qualify
from .rollout import LeagueBatch, update_side


@dataclass(frozen=True)
class Settings:
    steps: int = 64  # Plan-train §3, OPEN starting rollout horizon.
    # OPEN: no source. Initial settings for the supplied accelerator and wall-clock budget.
    lanes: int = 512
    bc_updates: int = 80
    bc_collect_every: int = 20
    dagger_after: int = 40
    bc_validate_every: int = 20
    gate_episodes: int = 192
    snapshot_every: int = 10
    opponent_groups: int = 4
    residual_lr: float = 3e-5
    delta_penalty: float = 0.01
    phase_a_kl: float = 0.01
    # Residual authority check interval in league updates (OPEN; user 2026-12-05: train it jointly, widen bit by bit).
    widen_every: int = 25


# Residual authority stages: plan-policy §4 and the phase-A curriculum (5 -> 20 -> 50 -> 100 %).
RESIDUAL_STAGES = (0.05, 0.2, 0.5, 1.0)


@torch.no_grad()
def widen(pilot, fraction):
    """Re-express a residual's learned offsets and exploration in the wider authority (train.pilot.model.widen)."""
    old = pilot.cfg.authority_fraction
    if old:
        scale = old / fraction
        output = pilot.net[-1]
        output.weight.mul_(scale)
        output.bias.mul_(scale)
        pilot.log_std.add_(output.bias.new_tensor(scale).log())
    pilot.cfg = replace(pilot.cfg, authority_fraction=fraction)


def exploration_from_bc(path):
    """Initial league exploration per side = its measured imitation error (bounded-action RMS of the last BC update).

    BC fits only the mean action, so the Gaussian log_std stays at its OPEN initial value (std 1 in latent units),
    which made the cloned fixed-wing fly near-random commands in the first league update (reach 1 %, caught 93 %).
    """
    rows = [json.loads(line) for line in path.read_text().splitlines() if '"phase": "bc"' in line]
    if not rows:
        return None
    last = rows[-1]["sides"]
    return {side: max(sqrt(max(float(last[side]["policy_loss"]), 0.0)), 1e-3) for side in SIDES}


def checkpoint(directory, brains, label, phase, update, run_update, elapsed_s, pilot=None):
    directory.mkdir(parents=True, exist_ok=True)
    for side, brain in zip(SIDES, brains, strict=True):
        save(directory / f"{side}.pt", brain, sim_version=SIM_VERSION)
    if pilot is not None:
        torch.save({"pilot": pilot.state_dict(), "residual_config": asdict(pilot.cfg)}, directory / "residual.pt")
    atomic_json(directory / "ready.json", {
        "label": label, "phase": phase, "update": update, "run_update": run_update, "elapsed_s": elapsed_s,
        "residual": pilot is not None,
    })


def gate_result(rows, update):
    # G3 tolerance and per-map protocol were recorded before any training in bars.md.
    tolerance = 0.03
    differences = {
        name: {side: pairs[i + 1]["win_rates"][side] - pairs[0]["win_rates"][side]
               for i, side in enumerate(SIDES)}
        for name, pairs in rows.items()
    }
    passed = all(abs(difference) <= tolerance for row in differences.values() for difference in row.values())
    return dict(passed=passed, paired_differences=differences, update=update, maps=rows)


def imitation(args, cfg, resources, brains, started):
    optimizer = [torch.optim.Adam(brain.parameters(), lr=PPOConfig.learning_rate) for brain in brains]
    environments = [
        make_env(name, pool, config, cfg.lanes, args.device, args.seed)
        for name, pool, config in resources
    ]
    datasets = []
    for update in range(1, cfg.bc_updates + 1):
        wall = perf_counter()
        refresh = update == 1 or (update - 1) % cfg.bc_collect_every == 0
        dagger = update > cfg.dagger_after
        if refresh:
            datasets = [collect_batch(env, brains, cfg.steps, dagger) for env in environments]
        results = []
        for i, (brain, opt) in enumerate(zip(brains, optimizer, strict=True)):
            stats = torch.stack([fit(brain, opt, dataset[i], PPOConfig.minibatches) for dataset in datasets]).mean(0)
            results.append({
                "policy_loss": float(stats[0]), "entropy": float(stats[1]), "value_loss": None, "approx_kl": None,
            })
        elapsed = perf_counter() - wall
        record = {
            "phase": "bc", "update": update, "run_update": update, "elapsed_s": perf_counter() - started,
            "transitions_per_s": len(resources) * cfg.lanes * cfg.steps * 2 / elapsed,
            "refresh": refresh, "dagger": dagger, "sides": dict(zip(SIDES, results, strict=True)),
        }
        append_json(args.out / "metrics.jsonl", record)
        print(json.dumps(record), flush=True)
        if args.exchange and update == 1:
            publish(args.out)
        if update % cfg.bc_validate_every == 0 or update == cfg.bc_updates:
            gate = gate_result(paired_eval(resources, brains, cfg.gate_episodes, args.seed + 1), update)
            append_json(args.out / "bc_validation.jsonl", gate)
            print(f"G3 after BC update {update}: {gate['paired_differences']}; passed={gate['passed']}", flush=True)
            atomic_json(args.out / "g3.json", gate)
            if gate["passed"] or update == cfg.bc_updates:
                checkpoint(args.out / "bc", brains, "bc", "bc", update, update, perf_counter() - started)
                if args.exchange:
                    publish(args.out)
                break
            if args.exchange:
                publish(args.out)
    for env in environments:
        env.close()
    return gate


def league(args, cfg, resources, brains, started, offset):
    use_residual, qualification = qualify(args.pilot_checkpoint, args.pilot_reports)
    if not use_residual and args.residual_always and args.pilot_checkpoint is not None:
        use_residual = True
        qualification = f"forced on by user decision (2026-12-05), phase-A gate: {qualification}"
    pilot = load_pilot(args.pilot_checkpoint, resources[0][2], args.device) if use_residual else None
    if pilot is not None and pilot.cfg.authority_fraction == 0:
        # Phase A kept 0 % (LQR won its gate). Open at the first stage; a zero output layer flies exactly as LQR.
        widen(pilot, RESIDUAL_STAGES[0])
    reference = freeze(pilot) if pilot is not None else None
    atomic_json(args.out / "residual.json", dict(enabled=use_residual, qualification=qualification))
    print(f"Residual pilot enabled={use_residual}: {qualification}", flush=True)

    pool = tuple(Opponents(teacher, brain, args.seed + i)
                 for i, (teacher, brain) in enumerate(zip(teachers(), brains, strict=True)))
    policies = [LeaguePolicy(brains[0], pilot), LeaguePolicy(brains[1])]
    optimizers, batches = [], []
    for i, policy in enumerate(policies):
        ppo_cfg = replace(PPOConfig(), epochs=args.ppo_epochs, minibatches=args.minibatches, target_kl=args.target_kl,
                          learning_rate=args.learning_rate)
        parameters = [{"params": policy.brain.parameters()}]
        if policy.pilot is not None:
            parameters.append({"params": policy.pilot.parameters(), "lr": cfg.residual_lr})
        opt = torch.optim.Adam(parameters, lr=ppo_cfg.learning_rate, fused=args.device == "cuda")
        optimizers.append(LeaguePPO(policy, ppo_cfg, optimizer=opt))
        batches.append([
            LeagueBatch(make_env(name, deck_pool, config, cfg.lanes, args.device, args.seed + i),
                        i, policy, pool[1 - i], cfg.opponent_groups, reference)
            for name, deck_pool, config in resources
        ])

    airframe = None
    if args.airframe_rl:
        from .airframe import AirframeConfig, AirframePolicy
        airframe = AirframePolicy(resources, AirframeConfig(population=args.airframe_population,
                                                             sigma=args.airframe_sigma),
                                  start_row=args.airframe_start_row, device=args.device, seed=args.seed + 7)
        for side_batches in batches:
            for batch in side_batches:
                batch.tally = airframe.tally
        print(f"Airframe policy on: {airframe.layout} from bank row {args.airframe_start_row}, "
              f"{len(airframe.fields)} geometry fields", flush=True)
        append_json(args.out / "airframe.jsonl", {"update": 0, **airframe.describe()})

    launch = perf_counter()
    update = 0
    # Widen the residual's authority when the fixed-wing learner's physical-failure rate at the current stage is no
    # worse than at the previous stage (counts from its own training games).
    window = [0, 0]  # [fixed-wing crashes, episodes] since the last check
    baseline = None
    while (args.updates is None or update < args.updates) and perf_counter() - launch < args.seconds:
        update += 1
        wall = perf_counter()
        fade = max(0.0, 1.0 - (wall - launch) / args.seconds)
        # A frozen side (not in --train-sides) keeps its weights and collects nothing (user, 2026-12-05: the cloned
        # fixed-wing degraded under RL; train the quad that flies on stage).
        proposal = airframe.propose() if airframe is not None else None
        stats = [
            update_side(side_batches, optimizer, cfg.steps, fade, fade * cfg.delta_penalty, cfg.phase_a_kl)
            if side in args.train_sides else {"frozen": True, "maps": {}, "mean_reward": 0.0}
            for side, side_batches, optimizer in zip(SIDES, batches, optimizers, strict=True)
        ]
        for result in stats:
            result.update(result.pop("optimizer", {}))
        if airframe is not None:
            step = airframe.update()
            append_json(args.out / "airframe.jsonl", {"update": update, "proposal": proposal, **step,
                                                       **airframe.describe()})
            print(f"airframe {update}: {proposal} {step}", flush=True)
        rate = len(resources) * len(args.train_sides) * cfg.lanes * cfg.steps / (perf_counter() - wall)
        record = {
            "phase": "league", "update": update, "run_update": offset + update, "elapsed_s": perf_counter() - started,
            "transitions_per_s": rate, "shaping_scale": fade, "sides": dict(zip(SIDES, stats, strict=True)),
            "opponents": {
                side: {opponent.name: {"games": opponent.games, "wins": opponent.wins, "weight": opponent.weight}
                       for opponent in opponent_pool.pool}
                for side, opponent_pool in zip(SIDES, pool, strict=True)
            },
        }
        if pilot is not None:
            for summary in stats[0]["maps"].values():
                window[0] += summary.get("outcomes", {}).get("crash_fw", 0) + summary.get("outcomes", {}).get("crash_both", 0)
                window[1] += summary.get("episodes", 0)
            record["residual_authority"] = pilot.cfg.authority_fraction
            if update % cfg.widen_every == 0 and window[1]:
                rate = window[0] / window[1]
                stages = [f for f in RESIDUAL_STAGES if f > pilot.cfg.authority_fraction]
                if stages and (baseline is None or rate <= baseline):
                    widen(pilot, stages[0])
                    if reference is not None:
                        widen(reference, stages[0])
                    record["residual_widened_to"] = stages[0]
                    print(f"Residual authority -> {stages[0]} (fixed-wing crash rate {rate:.3f}, baseline {baseline})",
                          flush=True)
                record["residual_window_crash_rate"] = rate
                baseline = rate if "residual_widened_to" in record else baseline
                window = [0, 0]
        append_json(args.out / "metrics.jsonl", record)
        print(json.dumps(record), flush=True)

        finishing = update == args.updates or perf_counter() - launch >= args.seconds
        if update == 1 or update % cfg.snapshot_every == 0 or finishing:
            label = f"league-{update:06d}"
            pool[0].snapshot(label, brains[0], pilot)
            pool[1].snapshot(label, brains[1])
            checkpoint(args.out / "checkpoints" / label, brains, label, "league", update, offset + update,
                       perf_counter() - started, pilot=pilot)
            if args.exchange:
                publish(args.out)

    for side_batches in batches:
        for batch in side_batches:
            batch.env.close()
    return update


def validate_geometry(path, config):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not map_config(MAPS[0], config).rules.enforce_quad_nogo:
        raise ValueError("G1 and league training require the quad no-go rule")
    active = json.loads(config.read_text())["start"]
    for name in MAPS:
        candidates = [row for row in rows if row["map"] == name and row["start"] == active]
        # G1 is report-only (user decision S22, 2026-12-05: train on the current starts, the quad stays the
        # slight underdog). The report must exist for the active start on each map; its rates are logged.
        if not candidates:
            raise ValueError(f"G1 report has no row for the active start on {name}")
        print(f"G1 {name}: win rates {candidates[-1]['win_rates']} (report-only, S22)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--g1-report", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--phase", choices=("all", "bc", "league"), default="all")
    # User's 30–45 minute league budget. Use the lower endpoint by default.
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--updates", type=int, help="optional PPO update stop")
    parser.add_argument("--pilot-checkpoint", type=Path)
    parser.add_argument("--pilot-reports", type=Path)
    parser.add_argument("--confirmed-bank", type=Path, help="optional dual-density, packed truth bank")
    parser.add_argument("--exchange", action="store_true", help="atomically publish archives for periodic download")
    parser.add_argument("--train-sides", nargs="+", choices=SIDES, default=list(SIDES),
                        help="sides that learn in the league; others stay frozen at their BC weights")
    parser.add_argument("--airframe-rl", action="store_true",
                        help="train the fixed-wing's airframe geometry as a policy inside the league (user, 2026-12-05)")
    parser.add_argument("--airframe-start-row", type=int, default=7, help="site truth bank row the airframe starts from")
    parser.add_argument("--airframe-population", type=int, default=32)
    parser.add_argument("--airframe-sigma", type=float, default=0.05)
    parser.add_argument("--residual-always", action="store_true",
                        help="train the phase-A residual jointly even if it missed its gate (user, 2026-12-05)")
    parser.add_argument("--skip-g3", action="store_true",
                        help="start the league even if the BC brains miss G3 (experiment, user 2026-12-05)")
    parser.add_argument("--ppo-epochs", type=int, default=PPOConfig.epochs)
    parser.add_argument("--minibatches", type=int, default=PPOConfig.minibatches)
    parser.add_argument("--target-kl", type=float, default=0.03,
                        help="PPO early stop; 0.01 (Spinning Up default) allowed only 1 step per update for these precise BC policies")
    parser.add_argument("--learning-rate", type=float, default=1e-4,
                        help="league PPO learning rate: fine-tuning a BC policy (OPEN; PPO default 3e-4 overshoots)")
    parser.add_argument("--min-exploration", type=float, default=0.0,
                        help="floor on the BC-derived exploration std in latent units (OPEN)")
    for name, value in asdict(Settings()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    cfg = Settings(**{name: getattr(args, name) for name in asdict(Settings())})
    if (args.seconds <= 0 or any(value <= 0 for value in asdict(cfg).values())
            or args.ppo_epochs < 1 or args.minibatches < 1 or (args.updates is not None and args.updates < 1)):
        parser.error("training settings and budget must be positive")
    validate_geometry(args.g1_report, args.config)
    torch.set_num_threads(2)  # Simulator benchmark CPU setting.
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    sim_settings = json.loads(args.config.read_text())
    if args.phase == "league":
        previous = json.loads((args.out / "run_config.json").read_text())
        if previous["sim"] != sim_settings or previous["seed"] != args.seed:
            raise ValueError("league geometry and seed must match the BC warm start")
    resources, designs = [], {}
    for name in MAPS:
        pool = load_pool(name, args.device, bank=args.confirmed_bank)
        split_bank(pool, held_out=False)
        designs[name] = [pool.hashes[row] for row in pool.bank.tolist()]
        resources.append((name, pool, map_config(name, args.config)))
    atomic_json(args.out / "training_designs.json", designs)
    atomic_json(args.out / "run_config.json", dict(
        training=asdict(cfg), fixed_confirmed_bank=True,
        confirmed_bank=str(args.confirmed_bank) if args.confirmed_bank else None,
        sim=sim_settings, seed=args.seed,
    ))
    if args.phase != "league":
        brains = [GRUBrain(side).to(args.device) for side in SIDES]
        gate = imitation(args, cfg, resources, brains, started)
    else:
        gate = json.loads((args.out / "g3.json").read_text())
        brains = [load(args.out / "bc" / f"{side}.pt", device=args.device, sim_version=SIM_VERSION).train()
                  for side in SIDES]
    updates = 0
    noise = exploration_from_bc(args.out / "metrics.jsonl")
    if noise is not None and args.phase != "bc":
        with torch.no_grad():
            for side, brain in zip(SIDES, brains, strict=True):
                noise[side] = max(noise[side], args.min_exploration)
                brain.log_std.fill_(log(noise[side]))
        print(f"League exploration std from BC error: {noise}", flush=True)
    if (gate["passed"] or args.skip_g3) and args.phase != "bc":
        updates = league(args, cfg, resources, brains, started, gate["update"])
    atomic_json(args.out / "training_done.json", dict(g3_passed=gate["passed"], league_updates=updates))
    if args.exchange:
        publish(args.out)
    if not gate["passed"]:
        print("G3 remains open. BC artifacts are available for diagnostics.", flush=True)


if __name__ == "__main__":
    main()
