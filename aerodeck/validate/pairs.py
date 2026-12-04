"""Create truth and predicted decks with matching runtime settings."""

import torch


def pair(builder, dataset, indices, *, toy=False, with_step_test=True, target=None):
    raw = torch.from_numpy(dataset.data["raw"][indices]).to(builder.device)
    if target is None:
        target = dataset.to_batch(indices, builder.device)
    if not toy:
        truth = builder.build_from_tables(raw, target, with_step_test=with_step_test)
        fitted = builder.build(raw, with_step_test=with_step_test)
        return truth, fitted
    from aerodeck.grammar import aero_features
    from aerodeck.runtime.builder import derive
    from .synthetic import toy_runtime

    with torch.inference_mode():
        prediction = builder.ensemble(aero_features(raw), target["mask"], target["refs"],
                                      table_std=False)
        truth = derive(toy_runtime(raw, target), with_step_test=with_step_test)
        fitted = derive(toy_runtime(raw, prediction), with_step_test=with_step_test)
        return truth, fitted
