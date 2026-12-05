"""Batched rectilinear interpolation with explicit domain flags (section 8.1)."""

import os
import warnings
from itertools import product
from threading import Lock

import torch

_triton_failed = False
_triton_failure_lock = Lock()


def _disable_triton(error):
    global _triton_failed
    with _triton_failure_lock:
        if _triton_failed:
            return
        _triton_failed = True
    warnings.warn(f"Aerodeck Triton lookup failed, using PyTorch lookup: {error}",
                  RuntimeWarning, stacklevel=3)


class Interpolator:
    def __init__(self, axes, *, device, dtype, batched=False):
        self.axes = tuple(torch.as_tensor(axis, dtype=dtype, device=device).contiguous() for axis in axes)
        self.strides = tuple(_strides(self.axes))
        self._accelerated = None
        if (batched and self.axes[0].is_cuda and dtype == torch.float32
                and not _triton_failed and os.environ.get("AERODECK_NO_TRITON") != "1"):
            try:
                from .interpolate_cuda import interpolate
                self._accelerated = interpolate
            except ImportError:
                pass
        self.bits = torch.tensor(list(product((0, 1), repeat=len(axes))),
                                 dtype=torch.long, device=device)
        self.offsets = (self.bits * torch.tensor(self.strides, device=device)).sum(-1)
        self._upper_corners = self.bits.bool().unbind(-1)
        self._widths = tuple(None if axis.requires_grad else axis[1:] - axis[:-1] for axis in self.axes)

    def __call__(self, table, batch_index, *queries, channel_index=None, ordered=False):
        """Query a (design[, channel], flat grid, values) table.

        Ordered queries cover every design in dimension 0 and, when grouped,
        every channel in the last dimension. The CUDA kernel uses their
        position instead of reading explicit indices.
        """
        if ordered and self._accelerated is not None and not _triton_failed and not (
            torch.is_grad_enabled() and (table.requires_grad or any(query.requires_grad for query in queries))
        ):
            try:
                return self._accelerated(table, self.axes, queries, channel_index is not None)
            except Exception as error:  # noqa: BLE001 - backend exception types vary across Triton versions.
                # Triton compiles lazily, including when a new query shape is seen.
                _disable_triton(error)
        base = 0
        weights = 1
        index_shape = batch_index.shape
        if channel_index is not None:
            index_shape = torch.broadcast_shapes(index_shape, channel_index.shape)
        invalid = torch.zeros_like(queries[0], dtype=torch.bool).expand(
            torch.broadcast_shapes(index_shape, *(query.shape for query in queries)))
        for axis, widths, stride, upper_corner, query in zip(
            self.axes, self._widths, self.strides, self._upper_corners, queries
        ):
            finite = torch.isfinite(query)
            invalid = invalid | ~finite | (query < axis[0]) | (query > axis[-1])
            point = torch.where(finite, query, axis[0]).clamp(axis[0], axis[-1])
            # Interpolators have at least two knots on every axis.
            lower = torch.searchsorted(axis, point.contiguous(), right=True).clamp(1, len(axis) - 1) - 1
            bottom = axis[lower]
            width = axis[lower + 1] - bottom if widths is None else widths[lower]
            fraction = (point - bottom) / width
            base = base + stride * lower
            weights = weights * torch.where(upper_corner, fraction[..., None], 1 - fraction[..., None])
        corners = base[..., None] + self.offsets
        if ordered and corners.shape[:-1] == table.shape[:-2]:
            # One query per table row (or per row and surface). Grid gather
            # avoids rebuilding broadcasted design/channel indices for each corner.
            values = table.gather(-2, corners[..., None].expand(*corners.shape, table.shape[-1]))
        elif channel_index is None:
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
