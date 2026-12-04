"""Recover exact deck metadata from the grammar's feature encoding."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _encoding():
    from aerodeck.grammar.design import AERO_SPEC, FIELD_INDEX, N_FEATURES, N_RAW

    # Reuse the order explicitly documented in grammar.design.aero_features:
    # continuous variables precede the one-hot slices.
    continuous = tuple(v for v in AERO_SPEC if v.kind == "continuous")
    continuous_indices = tuple(FIELD_INDEX[v.name] for v in continuous)
    low = tuple(v.bounds[0] for v in continuous)
    width = tuple(v.bounds[1] - v.bounds[0] for v in continuous)
    categories = []
    cursor = len(continuous)
    for variable in AERO_SPEC:
        if variable.kind != "continuous":
            lo, hi = (int(value) for value in variable.bounds)
            end = cursor + hi - lo + 1
            categories.append((cursor, end, lo, FIELD_INDEX[variable.name]))
            cursor = end
    return N_FEATURES, N_RAW, continuous_indices, low, width, tuple(categories)


def exact_metadata(features):
    from aerodeck.grammar.design import channel_mask
    from aerodeck.grammar.geometry import reference_values

    n_features, n_raw, indices, lower, width, categories = _encoding()
    if features.shape[-1] != n_features:
        # Keep the raw-feature-independent model API useful for toy encodings.
        return None, None
    count = len(indices)
    raw = features.new_zeros((len(features), n_raw))
    raw[:, indices] = features[:, :count] * features.new_tensor(width) + features.new_tensor(lower)
    for start, end, low, index in categories:
        raw[:, index] = features[:, start:end].argmax(-1) + low
    return channel_mask(raw), torch.stack(reference_values(raw), -1)
