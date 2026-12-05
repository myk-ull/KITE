"""Train and evaluate the Phase A residual pilot on confirmed decks."""

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import torch

from fixedwing.api import LQRPilot, ResidualConfig, ResidualPilot
from sim.api import SimConfig
from train.ppo import PPO, PPOConfig

from .courses import DEFAULT_LAP_S
from .dashboard import build as render_dashboard
from .evaluate import DESIGNS_PER_LAYOUT, EVAL_SEEDS, Panel, passes, score, split_banks
from .model import PilotPolicy
from .rollout import PilotBatch, collect
from .site import MAPS, load_pool, make_env

AUTHORITY = (0.05, 0.20, 0.50, 1.0)  # Phase A round 2 user decision.
KL_BAND = (0.01, 0.02)  # Phase A round 2 user decision.
SELECTION = ("Physical terminations must not increase and point captures must not decrease on either map. "
             "Minimize the mean of the map-by-scenario p95 cross-track distances. "
             "Advance only with a candidate at or below the LQR score. Ties retain the earlier checkpoint.")


@dataclass(frozen=True)
class PhaseAConfig:
    # Plan-train §3's initial rollout proposal and Round 1's measured lane count.
    rollout_steps: int = 64
    lanes_per_map: int = 2048
    # OPEN: no source. Network capacity and evaluation cadence.
    actor_width: int = 128
    critic_width: int = 128
    eval_every: int = 64
    lap_s: float = DEFAULT_LAP_S
    eval_seeds: tuple[int, ...] = EVAL_SEEDS
    eval_designs_per_layout: int = DESIGNS_PER_LAYOUT
    # Round 2 Antioch settled near this learning rate in the requested KL band.
    learning_rate: float = 2e-4
    # OPEN: no source. Maximum per-update learning-rate multiplier in either direction.
    lr_change: float = 1.25
    # OPEN: no source. Inherited residual exploration from Round 1.
    initial_log_std: float = ResidualConfig.initial_log_std


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def append(stream, value):
    line = json.dumps(value, allow_nan=False)
    stream.write(line + "\n")
    stream.flush()


def checkpoint(path, policy, ppo, phase, update, bank_info, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "pilot": policy.pilot.state_dict(),
        "critic": policy.critic.state_dict(),
        "optimizer": ppo.optimizer.state_dict(),
        "return_stats": ppo.return_stats.state_dict(),
        "residual_config": asdict(policy.pilot.cfg),
        "ppo_config": asdict(ppo.cfg),
        "phase_config": asdict(phase),
        "update": update,
        "bank_info": bank_info,
        "seed": args.seed,
        "selection": SELECTION,
    }
    pending = path.with_suffix(".tmp")
    torch.save(snapshot, pending)
    pending.replace(path)


def restore(path, policy, ppo, device):
    snapshot = torch.load(path, map_location=device, weights_only=True)
    policy.pilot.cfg = ResidualConfig(**snapshot["residual_config"])
    policy.pilot.load_state_dict(snapshot["pilot"])
    policy.critic.load_state_dict(snapshot["critic"])
    ppo.optimizer.load_state_dict(snapshot["optimizer"])
    ppo.return_stats.load_state_dict(snapshot["return_stats"])


def map_stats(stats):
    rewards, path, valid, failures, captures, episodes = stats.sum(dim=(0, 1)).tolist()
    return {
        "reward_per_step": rewards / (stats.shape[0] * stats.shape[1]),
        "mean_cross_track_m": path / valid if valid else None,
        "physical_terminations": int(failures),
        "waypoint_captures": int(captures),
        "completed_episodes": int(episodes),
    }


def adjust_lr(optimizer, kl, factor):
    low, high = KL_BAND
    if low <= kl <= high:
        return
    target = math.sqrt(low * high)
    change = math.sqrt(target / kl) if kl > 0 else factor
    multiplier = min(factor, max(1 / factor, change))
    for group in optimizer.param_groups:
        group["lr"] *= multiplier


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    phase = PhaseAConfig(
        rollout_steps=args.rollout_steps, lanes_per_map=args.lanes_per_map, actor_width=args.actor_width,
        critic_width=args.critic_width, eval_every=args.eval_every, lap_s=args.lap_s,
        eval_seeds=tuple(args.eval_seed or EVAL_SEEDS), eval_designs_per_layout=args.eval_designs_per_layout,
        learning_rate=args.learning_rate, initial_log_std=args.initial_log_std,
    )
    cfg = SimConfig()
    ppo_cfg = replace(PPOConfig(), learning_rate=phase.learning_rate, epochs=args.epochs,
                      minibatches=args.minibatches, normalize_returns=True)
    pilot = ResidualPilot(
        LQRPilot(cfg.pilot, max_load=cfg.rules.max_load),
        cfg=ResidualConfig(authority_fraction=0.0, hidden_size=phase.actor_width,
                           initial_log_std=phase.initial_log_std),
    ).to(args.device)
    policy = PilotPolicy(pilot, phase.critic_width).to(args.device)
    ppo = PPO(policy, ppo_cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "run.json", {
        "selection": SELECTION, "authority": AUTHORITY, "target_kl": KL_BAND,
        "phase": asdict(phase), "ppo": asdict(ppo_cfg), "seconds": args.seconds, "updates": args.updates,
    })
    print(SELECTION, flush=True)

    graph = args.device == "cuda" and not args.no_cuda_graph
    pools = {
        terrain: load_pool(terrain, args.device, bank=args.flat_bank if terrain == "flat" else args.site_bank,
                           limit=args.bank_limit)
        for terrain in args.map or MAPS
    }
    train_rows, held_out = split_banks(pools, phase.eval_designs_per_layout)
    panels, bank_info, envs = {}, {}, {}
    for terrain, pool in pools.items():
        env = envs[terrain] = make_env(terrain, phase.lanes_per_map, args.device, args.seed, pool=pool)
        if len(train_rows[terrain]) > env.n:
            raise ValueError(f"{terrain} has {len(train_rows[terrain])} training designs; increase --lanes-per-map")
        panels[terrain] = Panel(terrain, pool, held_out[terrain], args.device, phase.lap_s,
                                phase.eval_seeds, cuda_graph=graph)
        bank_info[terrain] = {
            "training_hashes": [pool.hashes[row] for row in train_rows[terrain].tolist()],
            "eval_hashes": panels[terrain].hashes,
            "bank_sha256": pool.bank_hash, "truth_sha256": pool.truth_hash, "source_counts": pool.deck_source_counts,
            "terrain_sha256": env.terrain.sha256, "checkpoint_sha256": pool.checkpoint_hash,
            "trust_sha256": pool.trust_hash, "pilot_base_sha256": env.pilot.hash,
        }
        print(json.dumps({"map": terrain, "training_designs": len(train_rows[terrain]),
                          "eval_designs": len(held_out[terrain])}), flush=True)

    started = perf_counter()
    baseline, baseline_trace = {}, {}
    for terrain, panel in panels.items():
        baseline[terrain], baseline_trace[terrain] = panel.run(panel.base)
        print(json.dumps({"baseline": terrain, "wall_s": baseline[terrain]["flight_wall_s"]}), flush=True)
    baseline_score = score(baseline)
    if baseline_score is None:
        raise RuntimeError("no LQR tracking samples for at least one map and scenario")

    best_path = args.out / "best" / "pilot.pt"

    def paired_traces(traces):
        return {name: {"lqr": baseline_trace[name], "pilot": traces[name]} for name in panels}

    def save_best(results, traces, update, value):
        checkpoint(best_path, policy, ppo, phase, update, bank_info, args)
        for terrain, panel in panels.items():
            write_json(best_path.parent / f"{terrain}.json",
                       panel.report(baseline[terrain], results[terrain], best_path))
        write_json(best_path.parent / "selection.json", {"update": update, "score": value,
                   "authority": pilot.cfg.authority_fraction, "lqr_score": baseline_score, "selection": SELECTION})
        write_json(best_path.parent / "replays.json", paired_traces(traces))

    best_score = baseline_score
    rejected_replay_score = math.inf
    save_best(baseline, baseline_trace, 0, best_score)
    update = 0
    last_eval_span = sum(row["flight_wall_s"] for row in baseline.values())
    stage_rows = []
    effective_path = best_path
    effective_authority = 0.0

    def progress():
        return update if args.updates is not None else perf_counter() - started

    budget = args.updates if args.updates is not None else args.seconds
    with (args.out / "metrics.jsonl").open("w") as metrics, (args.out / "evals.jsonl").open("w") as evals:
        append(evals, {"update": 0, "authority": 0, "baseline_score": baseline_score, "score": baseline_score,
                       "maps": baseline, "is_baseline": True})
        for stage, fraction in enumerate(AUTHORITY):
            if stage and progress() >= budget:
                break
            stage_started = progress()
            remaining_stages = len(AUTHORITY) - stage
            # Divide the requested remaining run budget equally among the remaining stages.
            stage_deadline = stage_started + (budget - stage_started) / remaining_stages
            if args.updates is not None:
                stage_deadline = math.ceil(stage_deadline)
            restore(effective_path, policy, ppo, args.device)
            policy.widen(fraction)
            # Adam's moments were accumulated in the previous output units.
            for parameter in (*pilot.net[-1].parameters(), pilot.log_std):
                ppo.optimizer.state.pop(parameter, None)
            with torch.no_grad():
                batches = [PilotBatch(env, ppo, phase.lap_s, train_rows[terrain], cuda_graph=graph)
                           for terrain, env in envs.items()]
            candidate_path = args.out / f"authority-{fraction:g}.pt"
            candidate_score = math.inf
            last_eval = None
            extended = False
            while True:
                delta_scale = max(0.0, 1.0 - progress() / budget)
                batch_started = perf_counter()
                rollout, stats = collect(batches, phase.rollout_steps, delta_scale)
                optim = ppo.update(rollout)
                values = torch.stack(tuple(optim.values())).tolist()
                if not all(math.isfinite(x) for x in values):
                    raise FloatingPointError(f"non-finite PPO metrics: {dict(zip(optim, values, strict=True))}")
                opt = dict(zip(optim, values, strict=True))
                lr = ppo.optimizer.param_groups[0]["lr"]
                adjust_lr(ppo.optimizer, opt["approx_kl"], phase.lr_change)
                update += 1
                transition_count = rollout.reward.numel()
                update_span = perf_counter() - batch_started
                row = {
                    "update": update, "elapsed_s": perf_counter() - started, "authority": fraction,
                    "brain_transitions": update * transition_count,
                    "transitions_per_s": transition_count / update_span,
                    "learning_rate": lr, "delta_penalty_scale": delta_scale, "optimizer": opt,
                    "maps": {terrain: map_stats(stats[:, i * phase.lanes_per_map:(i + 1) * phase.lanes_per_map])
                             for i, terrain in enumerate(envs)},
                }
                append(metrics, row)
                print(json.dumps(row), flush=True)
                del rollout, stats
                position = progress()
                # Reserve an evaluation before launching another update that
                # would leave too little time to measure its checkpoint.
                reserve = last_eval_span + update_span if args.seconds is not None else 0
                stage_due = position + reserve >= stage_deadline
                budget_due = position + reserve >= budget
                periodic = update % phase.eval_every == 0
                if not (periodic or stage_due or budget_due):
                    continue
                current, traces = {}, {}
                for terrain, panel in panels.items():
                    current[terrain], traces[terrain] = panel.run(pilot)
                last_eval_span = sum(result["flight_wall_s"] for result in current.values())
                value = score(current)
                accepted = passes(current, baseline)
                last_eval = {"update": update, "authority": fraction, "elapsed_s": perf_counter() - started,
                             "baseline_score": baseline_score, "score": value, "passes_lqr": accepted,
                             "maps": current}
                append(evals, last_eval)
                print(json.dumps({k: v for k, v in last_eval.items() if k != "maps"}), flush=True)
                if accepted and value < candidate_score:
                    candidate_score = value
                    checkpoint(candidate_path, policy, ppo, phase, update, bank_info, args)
                    if value < best_score:
                        best_score = value
                        save_best(current, traces, update, value)
                if not accepted and value is not None and value < rejected_replay_score and best_score == baseline_score:
                    rejected_replay_score = value
                    write_json(args.out / "candidate-replay.json", {
                        "maps": paired_traces(traces),
                        "selection": {"update": update, "authority": fraction, "eligible": False},
                    })
                render_dashboard(args.out)
                if budget_due or progress() >= budget:
                    break
                # A periodic evaluation can use the last evaluation-sized
                # window of the stage. Its result already measures the gate.
                stage_due = stage_due or (args.seconds is not None and progress() + last_eval_span >= stage_deadline)
                if math.isfinite(candidate_score) and (stage_due or extended):
                    break
                if stage_due:
                    # The incumbent remains available while this stage uses
                    # the remaining budget to find a qualifying checkpoint.
                    extended = True
                    stage_deadline = budget
                    print(json.dumps({"curriculum_waiting": fraction, "retained_authority": effective_authority}),
                          flush=True)

            if math.isfinite(candidate_score):
                effective_path = candidate_path
                effective_authority = fraction
            stage_rows.append({
                "authority": fraction, "last_update": last_eval["update"],
                "last_score": last_eval["score"], "last_passes_lqr": last_eval["passes_lqr"],
                "accepted_score": candidate_score if math.isfinite(candidate_score) else None,
                "retained_authority": effective_authority,
            })
            write_json(args.out / "stages.json", stage_rows)
            del batches
            if not math.isfinite(candidate_score):
                break

    copyfile(effective_path, args.out / "final.pt")
    render_dashboard(args.out)
    for env in (*envs.values(), *(panel.env for panel in panels.values())):
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    duration = parser.add_mutually_exclusive_group(required=True)
    duration.add_argument("--updates", type=int)
    duration.add_argument("--seconds", type=float)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2, help="same CPU settings as sim.bench")
    parser.add_argument("--map", action="append", choices=MAPS, help="restrict to a map for a local run")
    parser.add_argument("--site-bank", type=Path)
    parser.add_argument("--flat-bank", type=Path)
    parser.add_argument("--bank-limit", type=int, help="reduce the bank for a local run")
    parser.add_argument("--lanes-per-map", type=int, default=PhaseAConfig.lanes_per_map)
    parser.add_argument("--rollout-steps", type=int, default=PhaseAConfig.rollout_steps)
    parser.add_argument("--actor-width", type=int, default=PhaseAConfig.actor_width)
    parser.add_argument("--critic-width", type=int, default=PhaseAConfig.critic_width)
    parser.add_argument("--eval-every", type=int, default=PhaseAConfig.eval_every)
    parser.add_argument("--eval-seed", type=int, action="append")
    parser.add_argument("--eval-designs-per-layout", type=int, default=DESIGNS_PER_LAYOUT)
    parser.add_argument("--initial-log-std", type=float, default=PhaseAConfig.initial_log_std)
    parser.add_argument("--lap-s", type=float, default=PhaseAConfig.lap_s)
    parser.add_argument("--learning-rate", type=float, default=PhaseAConfig.learning_rate)
    parser.add_argument("--epochs", type=int, default=PPOConfig.epochs)
    parser.add_argument("--minibatches", type=int, default=PPOConfig.minibatches)
    parser.add_argument("--no-cuda-graph", action="store_true")
    args = parser.parse_args()
    positive = (args.updates, args.seconds, args.lanes_per_map, args.rollout_steps, args.threads, args.actor_width,
                args.critic_width, args.lap_s, args.learning_rate, args.epochs, args.minibatches, args.eval_every,
                args.eval_designs_per_layout, args.bank_limit)
    if any(value is not None and (value <= 0 or not math.isfinite(value)) for value in positive):
        parser.error("run duration, resource settings and learning rate must be finite and positive")
    if args.map and len(set(args.map)) != len(args.map):
        parser.error("each map may be selected once")
    train(args)


if __name__ == "__main__":
    main()
