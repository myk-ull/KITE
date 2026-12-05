"""Rescore recorded co-design finalists on a common held-out panel."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import torch
from scipy.stats import t

from aerodeck.grammar import RAW_FIELDS, design_hash
from fixedwing.api import DEFAULT_BANK, DEFAULT_CHECKPOINT, DEFAULT_TRUST
from policy.api import load
from sim.api import SIM_VERSION
from train.league.common import SIDES, wilson

from .__main__ import save, sha
from .evaluation import MAPS, RATES, Evaluator, fork_pool, make_env, play
from .report import atomic_text
from .search import layout_mask

VERIFICATION_SEED = int.from_bytes(b"CDV", "big")


@dataclass
class Candidate:
    key: str
    raw: torch.Tensor
    recorded: float | None = None
    generations: list[int] = field(default_factory=list)
    confirmed: bool = False


@dataclass
class Run:
    path: Path
    generations: int
    settings: dict
    baseline: Candidate
    sample: list[str]
    sample_recorded: float
    expected_sample_size: int
    timeouts: dict
    finalists: list[Candidate]
    ranked_count: int
    unscored_count: int
    missing: list[str]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--aether-run", type=Path, help="Optional local copy of the aether search output")
    parser.add_argument("--brains", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--games", type=int, default=256, help="Held-out starts per airframe per map")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), required=True)
    parser.add_argument("--top", type=int, default=6, help="Truth-confirmed airframes with individual recorded scores")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Held-out simulation seed (default: dedicated verification seed)")
    parser.add_argument("--batch-designs", type=int, default=4, help="Airframes simulated together per map")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    args = parser.parse_args()
    if args.games < 2 or min(args.top, args.batch_designs, args.threads) < 1:
        parser.error("use at least two games and positive --top, --batch-designs and --threads")
    if args.seed is not None and not 0 <= args.seed < 2**64:
        parser.error("--seed must fit a nonnegative 64-bit integer")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    return args


def load_pt(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def raw_rows(data):
    if tuple(data["raw_fields"]) != tuple(RAW_FIELDS):
        raise ValueError("artifact raw fields differ from the design grammar")
    return data["raw"].to(torch.float32)


def hashes(raw):
    return design_hash(raw.numpy())


def read_run(path, bank, provenance, top, designs):
    # state.pt is replaced atomically. Its history defines the snapshot even
    # when a search publishes more generations during verification.
    state = load_pt(path / "state.pt")
    history = state["history"]
    if not history:
        raise ValueError(f"{path} has no completed generations")
    metadata = state["metadata"]
    if metadata["sim_version"] != SIM_VERSION:
        raise ValueError(f"{path} uses SIM_VERSION {metadata['sim_version']}, current version is {SIM_VERSION}")
    mismatches = [name for name, value in provenance.items() if metadata["sha256"].get(name) != value]
    if mismatches:
        raise ValueError(f"{path} has different inputs for {', '.join(mismatches)}")

    settings = metadata["settings"]
    available = bank[layout_mask(bank, settings["layouts"])] if settings.get("layouts") else bank
    order = torch.randperm(len(available), generator=torch.Generator().manual_seed(settings["seed"]))
    sample = available if settings["all_baseline"] else available[order[: settings["baseline_size"]]]
    sample_keys = hashes(sample)
    designs.update(zip(sample_keys, sample, strict=True))
    best = state["baseline_best"]
    if best["hash"] not in sample_keys:
        raise ValueError(f"{path} baseline best is absent from its reproduced sample")
    baseline = Candidate(best["hash"], best["raw"], best["fitness"], confirmed=True)

    recorded, generation_bests, confirmed = {}, {}, set()
    score_ceiling = {}
    for row in history:
        generation = row["generation"]
        directory = path / "truth" / f"{generation:04d}"
        for name in ("candidates.pt", "confirmed.pt"):
            artifact_path = directory / name
            if not artifact_path.is_file():
                continue
            artifact = load_pt(artifact_path)
            raw = raw_rows(artifact)
            keys = hashes(raw)
            designs.update(zip(keys, raw, strict=True))
            if name == "confirmed.pt":
                if keys != list(artifact["design_hash"]):
                    raise ValueError(f"design hashes disagree in {artifact_path}")
                packed = set(artifact["truth_rows"].tolist())
                passes = artifact["accept_mask"] & artifact["density_pass"].all(-1)
                for i, key in enumerate(keys):
                    if i in packed and bool(passes[i]) and row["truth"].get(key) == "confirmed":
                        confirmed.add(key)
                        if row["best"] is not None:
                            ceiling = row["best"]["fitness"]
                            score_ceiling[key] = max(ceiling, score_ceiling.get(key, ceiling))
        for label in ("best", "evolved_best"):
            if entry := row.get(label):
                key, score = entry["hash"], entry["fitness"]
                recorded[key] = max(score, recorded.get(key, score))
                if label == "best":
                    generation_bests.setdefault(key, []).append(generation)
                if "raw" in entry:
                    designs[key] = torch.as_tensor(entry["raw"], dtype=torch.float32)
    if evolved := state.get("evolved_best"):
        designs[evolved["hash"]] = evolved["raw"]

    ranked = sorted(confirmed & recorded.keys(), key=lambda key: (-recorded[key], key))[:top]
    # These confirmed runners-up have no individual search score. Include
    # them as unranked so the held-out panel still covers the potential top N.
    cutoff = recorded[ranked[-1]] if len(ranked) == top else -float("inf")
    unscored = sorted(key for key in confirmed - recorded.keys() if score_ceiling.get(key, 1) >= cutoff)
    selected = dict.fromkeys([*ranked, *generation_bests, *unscored])
    missing = [key for key in selected if key not in designs]
    finalists = [
        Candidate(key, designs[key], recorded.get(key), generation_bests.get(key, []), key in confirmed)
        for key in selected if key in designs
    ]
    print(
        f"{path}: {len(history)} generations, {len(ranked)} ranked and {len(unscored)} unranked truth-confirmed, "
        f"{len(finalists)} unique finalists, {len(missing)} missing raw vectors",
        flush=True,
    )
    return Run(
        path, len(history), settings, baseline, sample_keys, history[-1]["baseline"]["mean"]["fitness"],
        history[-1]["baseline_gates"]["passed_both"],
        {name: history[-1]["maps"][name]["timeout_tick"] for name in MAPS},
        finalists, len(ranked), len(confirmed - recorded.keys()), missing,
    )


def simulation(args, runs, primary, designs, brains, seed, provenance):
    baseline_keys = list(dict.fromkeys(key for run in runs for key in run.sample))
    baseline = torch.stack([designs[key] for key in baseline_keys]).to(args.device)
    evaluator = Evaluator(args.config, args.device, baseline, brains, args.games, seed)
    baseline_pass = torch.stack([entry[-1].all(-1) for entry in evaluator.maps.values()]).all(0).tolist()
    passed = dict(zip(baseline_keys, baseline_pass, strict=True))
    samples = {
        run.path.name: [key for key in run.sample if passed[key]]
        for run in runs
    }
    for run in runs:
        sample = samples[run.path.name]
        if run.baseline.key not in sample:
            raise ValueError(f"{run.path} baseline best failed the verification device's surrogate gates")
        print(f"{run.path} baseline sample: {len(sample)} passed ({run.expected_sample_size} in search)", flush=True)

    candidates = {candidate.key: candidate.raw for run in runs for candidate in run.finalists}
    raw = torch.stack(list(candidates.values())).to(args.device) if candidates else baseline[:0]
    maps, flags = {}, []
    for name, (cfg, terrain, base_pool, _, _) in evaluator.maps.items():
        pool = fork_pool(base_pool)
        rows, map_flags = pool.register(raw)
        flags.append(map_flags.all(-1))
        base_rows = {key: i for i, key in enumerate(pool.hashes)}
        pool.set_bank(torch.tensor([base_rows[key] for key in samples[primary.path.name]], device=args.device))
        maps[name] = cfg, terrain, pool, dict(zip(candidates, rows.tolist(), strict=True))
    accepted = {key for key, ok in zip(candidates, torch.stack(flags).all(0).tolist(), strict=True) if ok}
    rejected = sorted(candidates.keys() - accepted)
    keys = list(dict.fromkeys([*(key for key in baseline_keys if passed[key]), *sorted(accepted)]))
    scores = {}
    bands = {}
    artifact = {
        "seed": seed,
        "games_per_map": args.games,
        "device": args.device,
        "threads": args.threads,
        "batch_designs": args.batch_designs,
        "sim_version": SIM_VERSION,
        "input_sha256": provenance,
        "metrics": list(RATES),
        "scores": scores,
        "samples": samples,
        "marker_bands": bands,
        "timeouts": primary.timeouts,
        "shared_baseline": primary.baseline.key,
        "rejected": rejected,
        "selection": {
            run.path.name: {
                "generations": run.generations,
                "settings": run.settings,
                "baseline_best": run.baseline.key,
                "baseline_recorded_fitness": run.baseline.recorded,
                "baseline_sample_recorded_fitness": run.sample_recorded,
                "finalists": [
                    {"hash": c.key, "fitness": c.recorded, "generations": c.generations, "confirmed": c.confirmed}
                    for c in run.finalists
                ],
            }
            for run in runs
        },
        "raw_fields": list(RAW_FIELDS),
        "raw_by_hash": {key: designs[key] for key in set(keys) | candidates.keys()},
    }
    for name, (cfg, terrain, pool, rows) in maps.items():
        started = perf_counter()
        lookup = {key: i for i, key in enumerate(pool.hashes)}
        lookup.update({key: rows[key] for key in accepted})
        for start in range(0, len(keys), args.batch_designs):
            group = keys[start : start + args.batch_designs]
            labels = torch.tensor([lookup[key] for key in group], device=args.device)
            ids = torch.arange(args.games, device=args.device).repeat(len(group))
            env = make_env(
                name, pool, cfg, len(ids), args.device, seed, terrain=terrain,
                auto_reset=False, env_indices=ids, timeout_tick=primary.timeouts[name],
            )
            try:
                # With one game per supplied row, the search's own aggregation
                # returns every lane's indicators, in design-major order.
                result, _ = play(env, labels.repeat_interleave(args.games), brains, 1)
                bands[name] = env._marker_band
            finally:
                env.close()
            part = result.to(device="cpu", dtype=torch.bool).view(len(group), args.games, len(RATES))
            scores.setdefault(name, {}).update(zip(group, part, strict=True))
            save(args.out / "games.pt", artifact)
            print(f"{name}: {start + len(group)}/{len(keys)} airframes ({perf_counter() - started:.1f}s)", flush=True)
    return scores, samples, bands, rejected


def fitness(rates):
    return rates[..., RATES.index("reach")] - rates[..., RATES.index("crash")]


def mean_interval(values, bounds, alpha=0.05):
    count = len(values)
    center = values.mean().item()
    se = values.std().item() / count**0.5
    if se == 0:
        # Bound the probability of an unseen value when all starts agree.
        unseen = 1 - (alpha / 2) ** (1 / count)
        return center, center + unseen * (bounds[0] - center), center + unseen * (bounds[1] - center)
    half = t.ppf(1 - alpha / 2, count - 1) * se
    return center, max(bounds[0], center - half), min(bounds[1], center + half)


def rate_interval(values):
    center = values.mean().item()
    # For fractional indicators (map or sample means), use one Bernoulli
    # equivalent per independent start, an upper bound on per-start variance.
    low, high = wilson(center * len(values), len(values))
    return center, max(0, low), min(1, high)


def cell(interval, percent=False):
    value, low, high = interval
    pattern = "{:.1%} [{:.1%}, {:.1%}]" if percent else "{:+.3f} [{:+.3f}, {:+.3f}]"
    return pattern.format(value, low, high)


def comparisons(keys, scores, baseline):
    reference = fitness(scores[baseline])
    paired = {key: fitness(scores[key]) - reference for key in keys}
    adjusted = {key: mean_interval(value, (-2, 2), 0.05 / len(paired)) for key, value in paired.items()}
    better = sorted((key for key, ci in adjusted.items() if ci[1] > 0), key=lambda key: -adjusted[key][0])
    return paired, adjusted, better


def report(args, runs, primary, seed, scores, samples, bands, rejected, elapsed):
    flat = {name: {key: value.double() for key, value in rows.items()} for name, rows in scores.items()}
    flat["Both maps"] = {
        key: torch.stack([flat[name][key] for name in MAPS]).mean(0) for key in flat[MAPS[0]]
    }
    finalists = {c.key for run in runs for c in run.finalists if c.key in flat["Both maps"]}
    both = flat["Both maps"]
    delta, family, better = comparisons(finalists, both, primary.baseline.key)
    nominal = sorted(
        key for key, values in delta.items() if mean_interval(values, (-2, 2))[1] > 0 and key not in better
    )
    leader_summary = ""
    if delta:
        leader = max(delta, key=lambda key: family[key][0])
        score = fitness(both[leader]).mean().item()
        interval = cell(mean_interval(delta[leader], (-2, 2)))
        leader_summary = (
            f"The highest-scoring finalist was `{leader}` at {score:+.3f}. "
            f"Its paired difference from the shared baseline was {interval} at the nominal 95% level."
        )
    total_games = sum(len(rows) * args.games for rows in scores.values())
    lines = [
        "# Held-out co-design verification",
        "",
        (
            "Evolved airframes that beat the shared baseline at the 95% familywise level were "
            + ", ".join(f"`{key}` ({cell(family[key])})" for key in better) + "."
            if better else "No evolved airframe beat the shared baseline at the 95% familywise level."
        ),
        "",
        *([leader_summary, ""] if leader_summary else []),
        f"Shared baseline best is `{primary.baseline.key}` from **{primary.path.name}**, "
        f"selected by the highest published baseline fitness ({primary.baseline.recorded:+.3f}).",
        "",
        f"Every scored airframe flew {args.games} held-out starts each on Blue Mountains and Flat with seed "
        f"`{seed}` on `{args.device}`. Search seeds were "
        f"{', '.join(str(x) for x in sorted({run.settings['seed'] for run in runs}))}. "
        "The same start IDs and marker band were used across every airframe within a map. "
        "The shared timeouts come from the search that supplied the shared baseline best.",
        "",
        "Games use the search's fixed-wing surrogate decks and deterministic actions from the frozen brains. "
        "The truth artifacts establish which finalists passed the offline gates at both map densities.",
        "",
        "Fitness is reach rate minus own-crash rate. Own crash includes the same events as search fitness "
        "and can overlap another outcome. The rates use 95% Wilson intervals with one independent unit per "
        "start, including for means across maps and baseline airframes. Fitness and paired differences use "
        "95% Student t intervals on start-level scores, with a bounded interval for constant samples. "
        "Both-map means pair maps by start ID. The headline uses Bonferroni-adjusted pooled paired intervals "
        "across the unique evolved finalists.",
        "",
        f"Evaluation completed {total_games:,} games in {elapsed / 60:.1f} minutes. [Per-game outcomes](games.pt)",
        "",
        "## Search snapshots",
        "",
    ]
    if nominal:
        lines.extend([
            "At the nominal 95% level, the paired intervals were positive for "
            + ", ".join(f"`{key}`" for key in nominal) + ".",
            "",
        ])
    for run in runs:
        name = run.path.name
        lines.append(
            f"- **{name}** through generation {run.generations}, {run.settings['games']} search starts per map. "
            f"Baseline mean uses {len(samples[name])} sampled designs ({run.expected_sample_size} passed in search). "
            f"{run.ranked_count} of {args.top} truth-confirmed finalists could be ranked by recorded fitness. "
            f"{run.unscored_count} truth-confirmed airframes lack individual search scores."
        )
        if run.missing:
            lines.append(f"  Missing raw vectors for {', '.join(f'`{key}`' for key in run.missing)}.")
        keys = [c.key for c in run.finalists if c.key in both]
        if run.baseline.key != primary.baseline.key and keys:
            _, intervals, run_winners = comparisons(keys, both, run.baseline.key)
            winners = ", ".join(f"`{key}` ({cell(intervals[key])})" for key in run_winners)
            lines.append(f"  {winners} beat this run's baseline best at the 95% familywise level." if winners
                         else "  No evolved finalist beat this run's baseline best at the 95% familywise level.")
    if rejected:
        lines.extend(["", "Verification surrogate gates excluded " + ", ".join(f"`{key}`" for key in rejected) + "."])
    lines.extend([
        "",
        "A generation winner is the best new proposal in that generation. The recorded score is the maximum "
        "individual search fitness in the snapshot. A confirmed runner-up with a missing score is included unranked "
        "when its generation winner's fitness leaves it in contention for the requested top count.",
        "",
    ])
    for name in ("Both maps", *MAPS):
        by_design = flat[name]
        base = fitness(by_design[primary.baseline.key])
        label = name.replace("_", " ").title()
        lines.extend([
            f"## {label}",
            "",
            "| Run / airframe | Search fitness (both maps) | Reach | Quad hit | Own crash | Timeout | Quad crash | "
            "Fitness | Δ shared best | Δ run best |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for run in runs:
            run_name = run.path.name
            run_best = fitness(by_design[run.baseline.key])
            baseline_mean = torch.stack([by_design[key] for key in samples[run_name]]).mean(0)
            entries = [
                (run.baseline.key, f"{run_name} / baseline best `{run.baseline.key}`",
                 run.baseline.recorded, by_design[run.baseline.key]),
                (None, f"{run_name} / baseline sample mean", run.sample_recorded, baseline_mean),
            ]
            for candidate in run.finalists:
                if candidate.key not in by_design:
                    continue
                truth = "truth confirmed" if candidate.confirmed else "truth unconfirmed"
                gen = f", gen {', '.join(map(str, candidate.generations))} best" if candidate.generations else ""
                title = f"{run_name} / `{candidate.key}` ({truth}{gen})"
                entries.append((candidate.key, title, candidate.recorded, by_design[candidate.key]))
            for key, title, original, rates in entries:
                points = fitness(rates)
                columns = [
                    title,
                    "—" if original is None else f"{original:+.3f}",
                    *(cell(rate_interval(values), percent=True) for values in rates.T),
                    cell(mean_interval(points, (-1, 1))),
                    cell((0, 0, 0) if key == primary.baseline.key else mean_interval(points - base, (-2, 2))),
                    cell((0, 0, 0) if key == run.baseline.key else mean_interval(points - run_best, (-2, 2))),
                ]
                lines.append("| " + " | ".join(columns) + " |")
        if name in bands:
            low, high = bands[name]
            ticks = primary.timeouts[name]
            lines.extend(["", f"Shared marker band {low:.2f}–{high:.2f} m and timeout of {ticks} physics ticks."])
        lines.append("")
    atomic_text(args.out / "report.md", "\n".join(lines))


def main():
    started = perf_counter()
    args = arguments()
    torch.set_num_threads(args.threads)
    paths = [*args.runs, *([args.aether_run] if args.aether_run is not None else [])]
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("run directory names must be distinct")
    brain_paths = {side: args.brains / f"{side}.pt" for side in SIDES}
    inputs = dict(
        brain_paths, geometry=args.config, bank=DEFAULT_BANK, trust=DEFAULT_TRUST, surrogate=DEFAULT_CHECKPOINT
    )
    provenance = {name: sha(path) for name, path in inputs.items()}
    bank = raw_rows(load_pt(DEFAULT_BANK))
    designs = {}
    runs = [read_run(path, bank, provenance, args.top, designs) for path in paths]
    primary = max(runs, key=lambda run: run.baseline.recorded)
    seeds = {run.settings["seed"] for run in runs}
    seed = args.seed
    if seed is None:
        seed = VERIFICATION_SEED
        while seed in seeds:
            seed += 1
    if seed in seeds:
        raise ValueError(f"verification seed {seed} was used in search")
    brains = tuple(load(brain_paths[side], device=args.device, sim_version=SIM_VERSION) for side in SIDES)
    if tuple(brain.side for brain in brains) != SIDES:
        raise ValueError("brain checkpoint sides do not match their filenames")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"held-out seed {seed}; shared baseline {primary.baseline.key} ({primary.path})", flush=True)
    scores, samples, bands, rejected = simulation(args, runs, primary, designs, brains, seed, provenance)
    report(args, runs, primary, seed, scores, samples, bands, rejected, perf_counter() - started)
    print(f"wrote {args.out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
