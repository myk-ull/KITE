"""Batched rectilinear interpolation with explicit domain flags (section 8.1)."""

from itertools import product

import torch


class Interpolator:
    def __init__(self, axes, *, device, dtype, batched=False):
        self.axes = tuple(torch.as_tensor(axis, dtype=dtype, device=device).contiguous() for axis in axes)
        self.strides = tuple(_strides(self.axes))
        self._accelerated = None
        if batched and self.axes[0].is_cuda and dtype == torch.float32:
            try:
                from .interpolate_cuda import interpolate
                self._accelerated = interpolate
            except ImportError:
                pass
        self.bits = torch.tensor(list(product((0, 1), repeat=len(axes))),
                                 dtype=torch.long, device=device)
        self.offsets = (self.bits * torch.tensor(self.strides, device=device)).sum(-1)

    def __call__(self, table, batch_index, *queries, channel_index=None, ordered=False):
        """Query a (design[, channel], flat grid, values) table.

        Ordered queries cover every design in dimension 0 and, when grouped,
        every channel in the last dimension. The CUDA kernel uses their
        position instead of reading explicit indices.
        """
        if ordered and self._accelerated is not None and not (
            torch.is_grad_enabled() and (table.requires_grad or any(query.requires_grad for query in queries))
        ):
            return self._accelerated(table, self.axes, queries, channel_index is not None)
        base = 0
        weights = 1
        index_shape = batch_index.shape
        if channel_index is not None:
            index_shape = torch.broadcast_shapes(index_shape, channel_index.shape)
        invalid = torch.zeros_like(queries[0], dtype=torch.bool).expand(
            torch.broadcast_shapes(index_shape, *(query.shape for query in queries)))
        for axis, stride, bits, query in zip(self.axes, self.strides, self.bits.unbind(-1), queries):
            finite = torch.isfinite(query)
            invalid = invalid | ~finite | (query < axis[0]) | (query > axis[-1])
            point = torch.where(finite, query, axis[0]).clamp(axis[0], axis[-1])
            # Interpolators have at least two knots on every axis.
            lower = torch.searchsorted(axis, point.contiguous(), right=True).clamp(1, len(axis) - 1) - 1
            fraction = (point - axis[lower]) / (axis[lower + 1] - axis[lower])
            base = base + stride * lower
            weights = weights * torch.where(bits.bool(), fraction[..., None], 1 - fraction[..., None])
        corners = base[..., None] + self.offsets
        if channel_index is None:
            values = table[batch_index[..., None], corners]
        else:
            values = table[batch_index[..., None], channel_index[..., None], corners]
        return (values * weights[..., None]).sum(-2), invalid


def _strides(axes):
    stride = 1
    strides = []
    for axis in reversed(axes):
        strides.append(stride)
        stride *= len(axis)
    return reversed(strides)
