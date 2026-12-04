"""Queue uncertain geometries, generate their truth, fine-tune, and rescore."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .data import TESTS, corner_mask, load_data, verify_holdouts
from .ensemble import load_ensemble
from .train import batches, fit, save_checkpoint

def _write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def _known_hashes(sources):
    import pyarrow.parquet as pq

    hashes = set()
    mission = set()
    for path in sources:
        index = pq.read_table(Path(path) / "index.parquet", columns=["hash", "payload_mass", "payload_x"])
        hashes.update(index["hash"].to_pylist())
        mission.update(zip(index["payload_mass"].to_pylist(), index["payload_x"].to_pylist()))
    if len(mission) != 1:
        raise ValueError("active learning requires a single fixed payload setting across original runs")
    return hashes, mission.pop()


@torch.inference_mode()
def select(checkpoint, sources, output, *, candidates, count, seed, device, batch_size, phase):
    from aerodeck.grammar import aero_features, channel_mask, design_hash, layout_family, sample

    if candidates < 1 or count < 1 or batch_size < 1:
        raise ValueError("candidate count, selection count and batch size must be positive")
    ensemble = load_ensemble(checkpoint, device)
    known, (payload_mass, payload_x) = _known_hashes(sources)
    raw = sample(candidates, seed=seed, phase=phase, payload_mass=payload_mass, payload_x=payload_x)
    hashes = np.array(design_hash(raw))
    layouts = np.array(layout_family(raw))
    # Preserve the predeclared canard/corner exclusions. The added run is
    # explicitly assigned to train by load_data(extra_train=...).
    eligible = (layouts != "canard") & ~corner_mask(raw)
    seen = set(known)
    use = []
    for index in np.flatnonzero(eligible):
        h = hashes[index]
        if h not in seen:
            seen.add(h)
            use.append(index)
    if not use:
        raise ValueError("no novel candidates outside the frozen holdout regions")
    raw, hashes, layouts = raw[use], hashes[use], layouts[use]
    scores = {key: [] for key in ("spread", "distance", "ood")}
    for idx in batches(np.arange(len(raw)), batch_size):
        block = torch.from_numpy(raw[idx]).to(device)
        pred = ensemble(aero_features(block), channel_mask(block), table_std=False)
        for key in scores:
            scores[key].append(pred[key].cpu().numpy())
    values = {key: np.concatenate(part) for key, part in scores.items()}
    # Project choice: one unit at each validation 95th-percentile scale gives
    # geometry distance and estimated model error equal weight in acquisition.
    score = np.zeros(len(raw))
    for key in ("spread", "distance"):
        reference = float(getattr(ensemble, f"{key}_threshold"))
        if np.isfinite(reference) and reference > 0:
            score += values[key] / reference
    order = np.lexsort((hashes, -score))[:count]
    _write_npz(output, raw=raw[order], hash=hashes[order], layout=layouts[order],
               score=score[order], **{key: value[order] for key, value in values.items()})
    print(f"queued {len(order)} of {len(raw)} eligible geometries from {candidates} candidates", flush=True)


def _write_truth(queue, output, workers):
    from aerodeck.dataset.generate import generate_range
    from aerodeck.dataset.plan import Run
    from aerodeck.dataset.scan import scan
    import pyarrow.parquet as pq

    rows = queue["raw"]

    @dataclass(frozen=True)
    class QueuedRun(Run):
        queue_sha256: str = ""

        def sampling_rows(self, start, stop):
            return rows[start:stop], np.full(stop - start, "active")

    # Reuse M1's generator, provenance, failure flags and index. The queue
    # digest is part of the manifest so retries reject a different selection.
    contract = QueuedRun(len(rows), queue_sha256=sha256(rows.tobytes()).hexdigest())
    generate_range(output, contract, workers=workers)
    scan(output, require_complete=True)
    index = pq.read_table(output / "index.parquet", columns=["finite_failure"])
    if all(index["finite_failure"].to_pylist()):
        raise RuntimeError("the truth generator failed for all queued rows")


def generate(queue_path, output, workers, toy=False):
    from aerodeck.grammar import design_hash

    if workers < 1:
        raise ValueError("--workers must be positive")
    with np.load(queue_path, allow_pickle=False) as file:
        queue = {key: file[key] for key in ("raw", "hash", "layout")}
    if not len(queue["raw"]) or not np.array_equal(queue["hash"], design_hash(queue["raw"])):
        raise ValueError("queue is empty or its raw rows do not match their hashes")
    if toy:
        from aerodeck.validate.synthetic import write_corpus
        write_corpus(queue["raw"], output)
    else:
        _write_truth(queue, Path(output), workers)


def retrain(initial_path, sources, extra, output, *, device, epochs, batch_size, seed, lr, minutes):
    before = torch.load(initial_path, map_location="cpu", weights_only=True)
    data = load_data(sources, extra_train=[extra])
    verify_holdouts(data, before["held_out"])
    training = before.get("training", {})
    after = fit(data, device=device, members=len(before["members"]), kind=before["model"]["kind"],
                epochs=epochs, learning_rate=lr, batch_size=batch_size, seed=seed,
                initial=before, max_minutes=minutes, objective=training.get("objective", "legacy"),
                cache_cuda=training.get("cache_cuda", False))
    verify_holdouts(data, after["held_out"])
    save_checkpoint(after, output)


@torch.inference_mode()
def report(before_path, after_path, sources, output, *, device, batch_size, limit=None, queue=None, extra=None):
    from aerodeck.runtime import DeckBuilder
    from aerodeck.validate.acceptance import evaluate
    from aerodeck.validate.reporting import report_header, write_report

    data = load_data(sources)
    orig = torch.load(before_path, map_location="cpu", weights_only=True)
    updated = torch.load(after_path, map_location="cpu", weights_only=True)
    verify_holdouts(data, orig["held_out"])
    verify_holdouts(data, updated["held_out"])
    before = DeckBuilder(before_path, device=device)
    after = DeckBuilder(after_path, device=device)
    lines = report_header("Active-learning round", "aerodeck.surrogate.active")
    lines += ["Both checkpoints are scored on the original frozen held-out hashes. "
              "The table score is the mean of NRMSE over nonzero channels and alpha regions.",
              f"Before `{before_path}`, after `{after_path}`.", ""]
    if queue is not None:
        with np.load(queue, allow_pickle=False) as selected:
            lines += [f"Selected {len(selected['raw'])} designs, {int(selected['ood'].sum())} flagged OOD.",
                      f"Median selected spread {np.median(selected['spread']):.5g}, "
                      f"median geometry distance {np.median(selected['distance']):.5g}.", ""]
    if extra is not None:
        import pyarrow.parquet as pq
        num = pq.read_metadata(Path(extra) / "index.parquet").num_rows
        change = updated["split_counts"]["train"] - orig["split_counts"]["train"]
        lines += [f"Truth index records {num}. Usable newly added training rows {change}.", ""]
    lines += ["| Split | Evaluated | Table score before | After | Change | Neutral p95 before | After |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    changes = []
    for name in TESTS:
        idx = data.split[name]
        idx = idx[np.argsort(data.hashes[idx])][:limit]
        a = evaluate(data, before, idx, batch_size=batch_size, runtime=False)
        b = evaluate(data, after, idx, batch_size=batch_size, runtime=False)
        change = b.table_score - a.table_score
        changes.append(change)
        lines.append(f"| {name} | {len(idx)} | {a.table_score:.6g} | {b.table_score:.6g} | {change:+.6g} | "
                     f"{a.neutral_p95()[0]:.3%} MAC | {b.neutral_p95()[0]:.3%} MAC |")
    tested = np.isfinite(changes)
    status = "unevaluated" if not tested.all() else ("pass" if np.mean(changes) < 0 else "fail")
    lines += ["", f"M4 mean held-out error reduction **{status}**."]
    write_report(output, lines)


def main(argv=None):
    from aerodeck.validate.reporting import REPORTS

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="step", required=True)

    def data_arguments(subparser):
        subparser.add_argument("--data", type=Path, action="append", required=True,
                               help="original O7 corpus directory, repeatable")
        subparser.add_argument("--device", default="cpu")
        subparser.add_argument("--batch-size", type=int, default=128)

    pick = commands.add_parser("select", help="score candidate geometries and write an exact-row manifest")
    data_arguments(pick)
    pick.add_argument("--checkpoint", type=Path, required=True)
    pick.add_argument("--queue", type=Path, required=True)
    pick.add_argument("--candidates", type=int, default=4096)
    pick.add_argument("--count", type=int, default=256)
    pick.add_argument("--seed", type=int, default=1)
    pick.add_argument("--phase", choices=("local", "global"), default="global")

    truth = commands.add_parser("generate", help="run the CPU truth generator on the queued raw rows")
    truth.add_argument("--queue", type=Path, required=True)
    truth.add_argument("--extra", type=Path, required=True)
    truth.add_argument("--workers", type=int, default=4)
    truth.add_argument("--device", choices=("cpu",), default="cpu")
    truth.add_argument("--toy", action="store_true")

    again = commands.add_parser("retrain", help="fine-tune the original ensemble on the augmented train split")
    data_arguments(again)
    again.add_argument("--before", type=Path, required=True)
    again.add_argument("--after", type=Path, required=True)
    again.add_argument("--extra", type=Path, required=True)
    again.add_argument("--epochs", type=int, default=10)
    again.add_argument("--seed", type=int, default=1)
    again.add_argument("--learning-rate", type=float, default=0.0002)
    again.add_argument("--max-minutes", type=float, default=30)

    show = commands.add_parser("report", help="compare both checkpoints on the original held-out designs")
    data_arguments(show)
    show.add_argument("--before", type=Path, required=True)
    show.add_argument("--after", type=Path, required=True)
    show.add_argument("--output", type=Path, default=REPORTS / "active_learning.md")
    show.add_argument("--queue", type=Path)
    show.add_argument("--extra", type=Path)
    show.add_argument("--limit", type=int)

    options = parser.parse_args(argv)
    if options.step == "select":
        select(options.checkpoint, options.data, options.queue, candidates=options.candidates,
               count=options.count, seed=options.seed, device=options.device,
               batch_size=options.batch_size, phase=options.phase)
    elif options.step == "generate":
        generate(options.queue, options.extra, options.workers, options.toy)
    elif options.step == "retrain":
        retrain(options.before, options.data, options.extra, options.after, device=options.device,
                epochs=options.epochs, batch_size=options.batch_size, seed=options.seed,
                lr=options.learning_rate, minutes=options.max_minutes)
    else:
        report(options.before, options.after, options.data, options.output, device=options.device,
               batch_size=options.batch_size, limit=options.limit, queue=options.queue, extra=options.extra)


if __name__ == "__main__":
    main()
