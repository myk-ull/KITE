"""Train a fixed-grid ensemble or a one-member field ablation on O7 data."""

import argparse
from contextlib import nullcontext
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from aerodeck import schema
from .data import estimate_drag_reference, estimate_scales, load_data
from .ensemble import Ensemble, LANDMARKS, validate_checkpoint
from .loss import ATTACHED, loss, loss_terms
from .model import AeroModel, CONTROL_HEAD_VERSION, TABLES

OBJECTIVES = ("legacy", "stability", "drag")
# Project choice, selected on the aether real-data validation sweep.
# Leave five minutes of the user's 45-minute run budget for data loading,
# OOD calibration and checkpoint output.
PRODUCTION_RECIPE = dict(width=256, depth=3, epochs=112, batch_size=256, learning_rate=0.0015,
                         max_minutes=40, objective="drag", local_static=True, cache_cuda=True,
                         patience=0)


def _autocast(device):
    # Project choice: bf16 matrix products on Ampere; physical outputs stay fp32.
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda" and torch.cuda.is_bf16_supported() else nullcontext())


def batches(indices, batch_size):
    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]


def _batch_reader(dataset, device, cache_cuda, verbose):
    if not cache_cuda or device.type != "cuda":
        return lambda indices: dataset.to_batch(indices, device)
    fields = (*TABLES, "mask", "refs")
    size = sum(dataset.data[key].nbytes for key in fields)
    free, _ = torch.cuda.mem_get_info(device)
    # Project choice: leave 2 GiB for model parameters, activations and batches.
    if size + (2 << 30) > free:
        if verbose:
            print("CUDA table cache does not fit; streaming batches from host memory", flush=True)
        return lambda indices: dataset.to_batch(indices, device)
    try:
        cache = {key: torch.from_numpy(dataset.data[key]).to(device) for key in fields}
    except torch.OutOfMemoryError:
        if verbose:
            print("CUDA table cache allocation failed; streaming batches from host memory", flush=True)
        return lambda indices: dataset.to_batch(indices, device)
    if verbose:
        print(f"CUDA table cache: {size / (1 << 30):.2f} GiB", flush=True)

    def read(indices):
        index = torch.as_tensor(indices, device=device)
        return {key: value.index_select(0, index) for key, value in cache.items()}

    return read


def fit(dataset, *, device="cpu", members=5, kind="grid", width=192, depth=3, epochs=30,
        batch_size=512, learning_rate=0.001, seed=0, max_minutes=70, initial=None, verbose=True,
        objective="legacy", local_static=False, cache_cuda=False, patience=8):
    device = torch.device(device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if members <= 0 or epochs <= 0 or batch_size <= 0:
        raise ValueError("members, epochs and batch size must be positive")
    if patience < 0 or max_minutes < 0:
        raise ValueError("patience and max_minutes must be nonnegative")
    if len(dataset.split["train"]) == 0 or len(dataset.split["val"]) == 0:
        raise ValueError("need at least one training and validation design")
    if kind == "field" and members != 1:
        raise ValueError("the neural-field ablation uses one member")
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown training objective {objective!r}")
    if initial:
        validate_checkpoint(initial)
        if len(initial["members"]) != members:
            raise ValueError("fine-tuning requires the original ensemble size")
        kind = initial["model"]["kind"]
    if objective == "drag" and kind != "grid":
        raise ValueError("the drag objective requires the fixed grid")

    started = perf_counter()
    if verbose:
        print("splits:", {key: len(value) for key, value in dataset.split.items()},
              "skipped:", dataset.skipped, flush=True)
    rng = np.random.default_rng(seed)
    train_set = dataset.split["train"]
    val_set = dataset.split["val"]
    features = dataset.features.to(device)
    attached = torch.as_tensor(ATTACHED, device=device, dtype=torch.float32)
    scales = estimate_scales(dataset) if initial is None else None
    read_batch = _batch_reader(dataset, device, cache_cuda, verbose)
    log_drag = objective == "drag"
    config = dict(features=features.shape[1], width=width, depth=depth, kind=kind,
                  local_static=local_static, log_drag=log_drag)
    if initial:
        config = dict(initial["model"])
    migrate_drag = bool(initial and log_drag and not config.get("log_drag", False))
    if migrate_drag:
        config["log_drag"] = True
    drag_reference = estimate_drag_reference(dataset) if log_drag and (not initial or migrate_drag) else None
    states, history = [], []
    for member in range(members):
        torch.manual_seed(seed + member)
        model = AeroModel(**config).to(device)
        if initial:
            incompatible = model.load_state_dict(initial["members"][member], strict=not migrate_drag)
            if migrate_drag:
                new_keys = {"drag_reference"} | {f"drag_head.{name}" for name in model.drag_head.state_dict()}
                if set(incompatible.missing_keys) != new_keys or incompatible.unexpected_keys:
                    raise ValueError("initial checkpoint does not match the fixed-grid drag migration")
        else:
            model.set_scales(scales)
        if drag_reference is not None:
            model.set_drag_reference(drag_reference)
        # Project choice: AdamW plus cosine decay, with validation selection.
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=device.type == "cuda")
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        best_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0
        deadline = started + max_minutes * 60 * (member + 1) / members if max_minutes else float("inf")
        for epoch in range(epochs):
            epoch_start = perf_counter()
            shuffled = rng.permutation(train_set)
            steps = 0
            model.train()
            for indices in batches(shuffled, batch_size):
                target = read_batch(indices)
                features_batch = features[indices]
                optimizer.zero_grad(set_to_none=True)
                with _autocast(device):
                    pred = model(features_batch, target["mask"], training_tables=log_drag)
                value = loss(model, pred, target, attached, objective=objective)
                value.backward()
                optimizer.step()
                steps += 1
                if perf_counter() >= deadline:
                    break
            schedule.step()
            model.eval()
            with torch.inference_mode():
                total = torch.zeros((), device=device)
                drag_total = torch.zeros_like(total)
                for indices in batches(val_set, batch_size):
                    target = read_batch(indices)
                    with _autocast(device):
                        pred = model(features[indices], target["mask"], training_tables=log_drag)
                    base_error, drag_error = loss_terms(model, pred, target, attached, objective=objective)
                    if drag_error is not None:
                        # Project choice: select the shared network by the same
                        # stability criterion as the baseline.
                        drag_total += drag_error * len(indices)
                    total += base_error * len(indices)
                value = (total / len(val_set)).item()
            row = dict(member=member, epoch=epoch + 1, steps=steps, val_loss=value,
                       seconds=perf_counter() - epoch_start)
            if log_drag:
                row["val_drag_loss"] = (drag_total / len(val_set)).item()
            history.append(row)
            if verbose:
                print(row, flush=True)
            if value < best_loss and (not log_drag or isfinite(row["val_drag_loss"])):
                best_loss = value
                best_state = {key: tensor.detach().to("cpu", copy=True)
                              for key, tensor in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            # Project choice: the legacy recipe stops after eight epochs
            # without a new best. Production runs the full cosine decay when
            # time permits because the pilot plateaued before that decay.
            if (patience and epochs_without_improvement >= patience) or perf_counter() >= deadline:
                break
        if best_state is None:
            raise RuntimeError(f"member {member} never produced a finite validation loss")
        states.append(best_state)

    # OOD calibration only needs masks, so release cached tables first.
    del read_batch
    # Project choice: calibrate the two empirical OOD cutoffs on validation (95th percentile).
    landmarks = dataset.features[rng.choice(train_set, min(len(train_set), LANDMARKS), replace=False)]
    networks = [AeroModel(**config) for _ in states]
    for model, state in zip(networks, states):
        model.load_state_dict(state)
    ensemble = Ensemble(networks, landmarks).to(device).eval()
    distances, spreads = [], []
    with torch.inference_mode():
        for indices in batches(val_set, batch_size):
            mask = torch.from_numpy(dataset.data["mask"][indices]).to(device)
            with _autocast(device):
                out = ensemble(features[indices], mask, table_std=False)
            distances.append(out["distance"].cpu())
            spreads.append(out["spread"].cpu())
    from aerodeck.validate.reporting import source_identity
    provenance = source_identity()
    return dict(schema_version=schema.SCHEMA_VERSION, control_head_version=CONTROL_HEAD_VERSION,
                model=config, members=states, provenance=provenance,
                landmarks=landmarks, distance_threshold=torch.cat(distances).quantile(0.95),
                spread_threshold=torch.cat(spreads).quantile(0.95),
                split_counts={key: len(value) for key, value in dataset.split.items()},
                split_policy=dataset.split_policy,
                split_layout_counts={key: {
                    str(layout): int(count) for layout, count in
                    zip(*np.unique(dataset.layouts[rows], return_counts=True))
                } for key, rows in dataset.split.items()},
                held_out={key: dataset.hashes[value].tolist() for key, value in dataset.split.items() if key != "train"},
                training=dict(objective=objective, batch_size=batch_size, learning_rate=learning_rate,
                              epochs=epochs, max_minutes=max_minutes, cache_cuda=cache_cuda, patience=patience),
                history=history, seconds=perf_counter() - started)


def save_checkpoint(payload, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="append", required=True, type=Path, help="O7 run directory (repeatable)")
    parser.add_argument("--extra-train", action="append", default=[], type=Path,
                        help="Additional active-learning run excluded from the random holdout")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial", type=Path, help="Fine-tune this checkpoint at the specified learning rate")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--recipe", choices=("production",), help="use the measured five-member 3090 recipe")
    parser.add_argument("--split-policy", choices=("ood-holdouts", "all-layouts"),
                        default="ood-holdouts", help="all-layouts applies stable random splits to every family")
    parser.add_argument("--kind", choices=("grid", "field"), default="grid")
    parser.add_argument("--members", type=int, help="default: five for grid, one for field")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-minutes", type=float, help="training budget; 0 disables")
    parser.add_argument("--patience", type=int, help="validation plateau epochs; 0 disables")
    parser.add_argument("--objective", choices=OBJECTIVES)
    parser.add_argument("--local-static", action=argparse.BooleanOptionalAction,
                        help="predict the local CL and Cm slopes directly")
    parser.add_argument("--cache-cuda", action=argparse.BooleanOptionalAction,
                        help="keep tables in GPU memory when space permits")
    options = parser.parse_args(argv)
    initial = torch.load(options.initial, map_location="cpu", weights_only=True) if options.initial else None
    kind = initial["model"]["kind"] if initial else options.kind
    default_members = len(initial["members"]) if initial else (1 if kind == "field" else 5)
    settings = {}
    if initial:
        prior = initial.get("training", {})
        settings.update({key: prior[key] for key in ("objective", "cache_cuda") if key in prior})
    if options.recipe == "production":
        if kind != "grid":
            parser.error("--recipe production requires --kind grid")
        settings.update(PRODUCTION_RECIPE)
    settings.update({key: getattr(options, key) for key in PRODUCTION_RECIPE
                     if getattr(options, key) is not None})
    data = load_data(options.data, extra_train=options.extra_train, split_policy=options.split_policy)
    members = default_members if options.members is None else options.members
    checkpoint = fit(data, device=options.device, members=members, kind=kind,
                     seed=options.seed, initial=initial, **settings)
    save_checkpoint(checkpoint, options.output)


if __name__ == "__main__":
    main()
