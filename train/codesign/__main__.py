"""Evolve fixed-wing airframes through paired games against frozen league brains."""

import argparse
import math
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import torch

from aerodeck.grammar.design import RAW_FIELDS
from aerodeck.runtime.trust import LAYOUT_FAMILIES
from aerodeck.validate.confirm import DEFAULT_CACHE
from fixedwing.api import DEFAULT_BANK, DEFAULT_CHECKPOINT, DEFAULT_TRUST
from policy.api import load
from sim.api import SIM_VERSION
from train.league.common import SIDES

from . import handoff
from .evaluation import Evaluator, outcome_summary
from .search import DEFAULT_MUTATION_SCALE, Search, layout_mask

FORMAT_VERSION = 1


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brains", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="League geometry JSON")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument(
        "--layouts", nargs="+", choices=LAYOUT_FAMILIES, help="Restrict the baseline and search to these families"
    )
    parser.add_argument("--generations", type=int, help="OPEN total generation target, including completed generations")
    parser.add_argument(
        "--seconds", type=float, help="OPEN wall-time budget for this invocation, checked between generations"
    )
    # OPEN search settings for the fallback in plan-tasks §7.
    parser.add_argument("--population", type=int, default=32, help="OPEN proposals per generation (default 32)")
    parser.add_argument("--games", type=int, default=64, help="OPEN common starts per map (default 64)")
    parser.add_argument(
        "--baseline-size",
        type=int,
        default=16,
        help="OPEN seeded sample from the site truth bank (default 16, omit sampling with --all-baseline)",
    )
    parser.add_argument("--all-baseline", action="store_true", help="Screen and score the full site bank")
    parser.add_argument(
        "--mutation-scale",
        "--step-size",
        type=float,
        default=DEFAULT_MUTATION_SCALE,
        help="OPEN per-field Gaussian standard deviation in trust-box units (default %(default)s)",
    )
    parser.add_argument(
        "--elite-fraction", type=float, default=0.25, help="OPEN selected fraction per layout (default 0.25)"
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for start panel and search")
    parser.add_argument("--threads", type=int, help="PyTorch CPU thread count")
    parser.add_argument("--confirm", action="store_true", help="Run the offline truth gates after each generation")
    parser.add_argument("--top-k", type=int, default=2, help="OPEN number of candidate designs to confirm (default 2)")
    parser.add_argument("--confirm-workers", type=int, default=1, help="Truth table generation workers")
    parser.add_argument("--truth-cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    if args.generations is None and args.seconds is None:
        args.generations = 2  # OPEN fallback run length.
    for name in ("population", "games", "baseline_size", "top_k", "confirm_workers", "threads", "generations"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("mutation_scale", "elite_fraction", "seconds"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.elite_fraction > 1:
        parser.error("--elite-fraction must be at most one")
    if args.seed < 0 or args.seed >= 2**64:
        parser.error("--seed must fit a nonnegative Torch generator seed")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("--device mps requires an available PyTorch MPS backend")
    if args.layouts is not None:
        args.layouts = tuple(name for name in LAYOUT_FAMILIES if name in args.layouts)
    return args


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def configuration(args):
    paths = {side: args.brains / f"{side}.pt" for side in SIDES}
    paths.update(geometry=args.config, bank=DEFAULT_BANK, trust=DEFAULT_TRUST, surrogate=DEFAULT_CHECKPOINT)
    settings = {
        key: getattr(args, key)
        for key in (
            "device",
            "population",
            "games",
            "baseline_size",
            "all_baseline",
            "mutation_scale",
            "elite_fraction",
            "seed",
            "threads",
            "confirm",
            "top_k",
        )
    }
    if args.layouts is not None:
        settings["layouts"] = args.layouts
    return {
        "format_version": FORMAT_VERSION,
        "sim_version": SIM_VERSION,
        "torch_version": str(torch.__version__),
        "sha256": {key: sha(path) for key, path in paths.items()},
        "settings": settings,
    }


def unique_candidates(proposals, bank, incumbent):
    # Reject duplicate vectors and distinguish newly evolved airframes from
    # even those starting bank rows outside the sampled baseline.
    reference = bank if incumbent is None else torch.cat((bank, incumbent[None]))
    keys, inverse = torch.unique(torch.cat((reference, proposals)), dim=0, return_inverse=True)
    codes = inverse[len(reference) :]
    in_reference = torch.zeros(len(keys), dtype=torch.bool, device=proposals.device)
    in_reference[inverse[: len(reference)]] = True
    available = torch.where(~in_reference[codes])[0]
    first = codes.new_full((len(keys),), len(proposals))
    first.scatter_reduce_(0, codes[available], available, reduce="amin")
    return proposals[available[first[codes[available]] == available]]


def record(raw, index, rates, by_map, details):
    maps = {name: outcome_summary(values[index]) | details[name][index] for name, values in by_map.items()}
    key = next(iter(maps.values()))["hash"]
    return {"raw": raw[index].cpu(), "hash": key, **outcome_summary(rates[index]), "by_map": maps}


def public(row):
    return None if row is None else {key: value for key, value in row.items() if key != "raw"}


def confirmation(args, generation, raw, hashes):
    if not len(raw):
        return {}
    directory = args.out / "truth" / f"{generation:04d}"
    request = directory / "candidates.pt"
    output = directory / "confirmed.pt"
    handoff.candidates(raw, request)
    result = handoff.confirm(request, output, DEFAULT_CHECKPOINT, args.confirm_workers, args.device, args.truth_cache)
    accepted = set()
    if result["published"]:
        artifact = torch.load(output, map_location="cpu", weights_only=True)
        accepted = {key for key, ok in zip(artifact["design_hash"], artifact["accept_mask"], strict=True) if bool(ok)}
    return {key: "confirmed" if key in accepted else "rejected" for key in hashes}


def generation(args, state, evaluator, search, rng):
    start = perf_counter()
    number = len(state["history"]) + 1
    parents = state["parents"].to(args.device)
    incumbent = state["evolved_best"]
    incumbent_raw = None if incumbent is None else incumbent["raw"].to(args.device)
    proposals = search.propose(parents, args.population, rng)
    fresh = unique_candidates(proposals, search.bank, incumbent_raw)
    challengers = fresh if incumbent_raw is None else torch.cat((fresh, incumbent_raw[None]))
    passed, by_map, details, gates, map_timings = evaluator.evaluate(challengers)
    raw = torch.cat((evaluator.baseline, challengers[passed]))
    rates = torch.stack(list(by_map.values())).mean(0)
    fitness = rates[:, 0] - rates[:, 2]
    n_base = len(evaluator.baseline)
    n_fresh = int(passed[: len(fresh)].sum())
    baseline = record(raw, int(fitness[:n_base].argmax()), rates, by_map, details)

    # The incumbent was scored on this generation's maps alongside every
    # challenger. Keep it on ties to avoid replacing it on equal evidence.
    fresh_ids = torch.arange(n_base, n_base + n_fresh, device=args.device)
    ranked = fresh_ids[torch.argsort(fitness[fresh_ids], descending=True, stable=True)]
    best = record(raw, int(ranked[0]), rates, by_map, details) if len(ranked) else None
    previous = record(raw, len(raw) - 1, rates, by_map, details) if incumbent is not None and bool(passed[-1]) else None
    evolved = previous
    if best is not None and (previous is None or best["fitness"] > previous["fitness"]):
        evolved = best

    parents = search.select(parents, raw, fitness)
    evaluation_s = perf_counter() - start
    print(
        f"generation {number}: {n_fresh}/{args.population} new passes on both maps, "
        f"baseline {baseline['fitness']:+.3f}, "
        f"evolved {evolved['fitness'] if evolved else float('nan'):+.3f}, evaluation {evaluation_s:.2f}s",
        flush=True,
    )

    truth = {}
    if args.confirm:
        rows = ranked[: args.top_k]
        hashes = [details[next(iter(details))][i]["hash"] for i in rows.tolist()]
        truth = confirmation(args, number, raw[rows], hashes)
    row = {
        "generation": number,
        "seconds": perf_counter() - start,
        "evaluation_seconds": evaluation_s,
        "maps": map_timings,
        "proposals": args.population,
        "duplicate_proposals": len(proposals) - len(fresh),
        "new_passed_both": n_fresh,
        "gate_counts": gates,
        "baseline_gates": evaluator.baseline_gate,
        "baseline": {
            "mean": outcome_summary(rates[:n_base].mean(0)),
            "by_map": {name: outcome_summary(values[:n_base].mean(0)) for name, values in by_map.items()},
            "best": public(baseline),
        },
        "mean": outcome_summary(rates[fresh_ids].mean(0)) if n_fresh else None,
        "mean_by_map": {name: outcome_summary(values[fresh_ids].mean(0)) for name, values in by_map.items()}
        if n_fresh
        else None,
        "best": public(best),
        "evolved_best": public(evolved),
        "distribution_mean": search.mean(parents),
        "distribution_layout_mix": search.layout_mix(parents),
        "truth": truth,
    }
    state.update(parents=parents.cpu(), rng=rng.get_state(), baseline_best=baseline, evolved_best=evolved)
    state["truth"].update(truth)
    state["history"].append(row)
    return row


def run(args, started):
    from .report import publish

    meta = configuration(args)
    path = args.out / "state.pt"
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["metadata"] != meta:
            raise ValueError("resume inputs or search settings differ from state.pt")
        rng.set_state(state["rng"])
        if state["history"]:
            publish(args.out, state)
        if args.generations is not None and len(state["history"]) >= args.generations:
            return
    else:
        state = {"metadata": meta, "history": [], "truth": {}}
    bank = torch.load(DEFAULT_BANK, weights_only=True, map_location="cpu")
    if tuple(bank["raw_fields"]) != tuple(RAW_FIELDS):
        raise ValueError("training bank order differs from the raw design grammar")
    raw = bank["raw"].to(device=args.device, dtype=torch.float32)
    if args.layouts is not None:
        raw = raw[layout_mask(raw, args.layouts)]
        if not len(raw):
            raise ValueError(f"the site bank has no designs for --layouts {' '.join(args.layouts)}")
    baseline_rng = torch.Generator().manual_seed(args.seed)
    baseline_order = torch.randperm(len(raw), generator=baseline_rng)
    baseline = raw if args.all_baseline else raw[baseline_order[: args.baseline_size].to(args.device)]
    brains = tuple(load(args.brains / f"{side}.pt", device=args.device, sim_version=SIM_VERSION) for side in SIDES)
    if tuple(brain.side for brain in brains) != SIDES:
        raise ValueError("brain checkpoint sides do not match their filenames")
    evaluator = Evaluator(args.config, args.device, baseline, brains, args.games, args.seed)
    search = Search(raw, evaluator.trust, args.mutation_scale, args.elite_fraction, layouts=args.layouts)
    if not path.exists():
        state.update(
            parents=search.bank.cpu(),
            rng=rng.get_state(),
            evolved_best=None,
            initial_distribution_mean=search.mean(search.bank),
            initial_distribution_layout_mix=search.layout_mix(search.bank),
        )
        save(path, state)
    print(
        f"setup {perf_counter() - started:.2f}s, {len(evaluator.baseline)}/{len(baseline)} baseline designs "
        "pass on both maps",
        flush=True,
    )
    while args.generations is None or len(state["history"]) < args.generations:
        if args.seconds is not None and perf_counter() - started >= args.seconds:
            print(f"wall-time budget reached with {len(state['history'])} saved generations", flush=True)
            break
        row = generation(args, state, evaluator, search, rng)
        save(path, state)
        publish(args.out, state)
        print(f"generation {row['generation']} saved in {row['seconds']:.2f}s", flush=True)


def main():
    started = perf_counter()
    args = arguments()
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(f"another co-design run owns {args.out}") from exc
        run(args, started)
    print(f"wall time {perf_counter() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
