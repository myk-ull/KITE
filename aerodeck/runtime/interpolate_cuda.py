"""One-kernel multilinear lookup for the runtime's contiguous CUDA tables."""

from math import prod

import torch
import triton
import triton.language as tl


@triton.jit
def _bracket(axis, q, n: tl.constexpr, steps: tl.constexpr):
    lo = tl.load(axis)
    hi = tl.load(axis + n - 1)
    finite = tl.abs(q) < float("inf")
    bad = ~finite | (q < lo) | (q > hi)
    clipped = tl.minimum(tl.maximum(tl.where(finite, q, lo), lo), hi)
    left = tl.full(q.shape, 0, tl.int32)
    right = tl.full(q.shape, n - 1, tl.int32)
    for _ in tl.static_range(steps):
        middle = (left + right) // 2
        lower_half = clipped < tl.load(axis + middle)
        left, right = tl.where(lower_half, left, middle), tl.where(lower_half, middle, right)
    lower = tl.load(axis + left)
    upper = tl.load(axis + left + 1)
    return left, (clipped - lower) / (upper - lower), bad


@triton.jit
def _sample(table, axis0, axis1, axis2, query0, query1, query2, result, flags,
            nquery: tl.constexpr, per_design: tl.constexpr, channels: tl.constexpr,
            nc: tl.constexpr, d0: tl.constexpr, d1: tl.constexpr, d2: tl.constexpr,
            steps0: tl.constexpr, steps1: tl.constexpr, steps2: tl.constexpr,
            block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    q = i // nc
    coeff = i % nc
    alive = q < nquery
    design = q // per_design
    grouped = design * channels + q % channels
    # The resident table can exceed 2**31 elements in a large simulator batch.
    table_start = grouped.to(tl.int64) * d0 * d1 * d2 * nc + coeff

    index0, fraction0, bad0 = _bracket(axis0, tl.load(query0 + q, alive, 0), d0, steps0)
    index1, fraction1, bad1 = _bracket(axis1, tl.load(query1 + q, alive, 0), d1, steps1)
    if d2 > 1:
        index2, fraction2, bad2 = _bracket(axis2, tl.load(query2 + q, alive, 0), d2, steps2)
    else:
        index2, fraction2, bad2 = 0, 0., False

    total = tl.full((block,), 0, tl.float32)
    for k0 in tl.static_range(2):
        w0 = fraction0 if k0 else 1 - fraction0
        for k1 in tl.static_range(2):
            w1 = fraction1 if k1 else 1 - fraction1
            base = table_start + ((index0 + k0) * d1 + index1 + k1) * d2 * nc
            if d2 > 1:
                low = tl.load(table + base + index2 * nc, alive, 0)
                high = tl.load(table + base + (index2 + 1) * nc, alive, 0)
                point = low + fraction2 * (high - low)
            else:
                point = tl.load(table + base, alive, 0)
            total += point * (w0 * w1)
    tl.store(result + i, total, alive)
    tl.store(flags + q, bad0 | bad1 | bad2, alive & (coeff == 0))


def interpolate(table, axes, queries, grouped):
    shape = torch.broadcast_shapes(*(query.shape for query in queries))
    channels = shape[-1] if grouped else 1
    count = prod(shape)
    values = torch.empty((*shape, table.shape[-1]), device=table.device, dtype=table.dtype)
    flags = torch.empty(shape, device=table.device, dtype=torch.bool)
    if not count:
        return values, flags
    coords = [torch.broadcast_to(query, shape).contiguous() for query in queries]
    axis0, axis1 = axes[:2]
    query0, query1 = coords[:2]
    axis2, query2 = (axes[2], coords[2]) if len(axes) == 3 else (axis1, query1)
    d0, d1, d2 = len(axis0), len(axis1), len(axis2) if len(axes) == 3 else 1
    # Project choice: one block contains enough lanes for several queries.
    block = 128
    _sample[(triton.cdiv(values.numel(), block),)](
        table, axis0, axis1, axis2, query0, query1, query2, values, flags,
        count, prod(shape[1:]), channels, table.shape[-1], d0, d1, d2,
        (d0 - 2).bit_length(), (d1 - 2).bit_length(), max(0, d2 - 2).bit_length(), block
    )
    return values, flags
