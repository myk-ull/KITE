"""Batched terrain queries in game-frame ENU metres (plan-sim §8)."""

import hashlib
from pathlib import Path

import torch


class Heightmap:
    """Sample a square heightmap with rows increasing north and columns increasing east."""

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str) -> "Heightmap":
        """Load a terrain .pt asset and transfer its datum-relative grid to the device."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        heights = data["heights"]
        # An odd grid centres a sample at ENU (0, 0). Bilinear interpolation needs neighbours.
        if (
            heights.dtype != torch.float32
            or heights.ndim != 2
            or heights.shape[0] != heights.shape[1]
            or heights.shape[0] < 3
            or heights.shape[0] % 2 != 1
        ):
            raise ValueError(f"{path}: heights must be an odd square float32 grid with an interior sample")

        cell_m = float(data["cell_m"])
        half_width_m = float(data["half_width_m"])
        if not (0.0 < half_width_m < float("inf") and half_width_m == (heights.shape[0] // 2) * cell_m):
            raise ValueError(f"{path}: grid size, cell spacing and half-width disagree")

        terrain = cls()
        terrain.name = data["name"]
        terrain.sha256 = data["sha256"]
        terrain.cell_m = cell_m
        terrain.half_width_m = half_width_m
        terrain.datum_m = float(data["datum_m"])
        terrain._heights = (heights - terrain.datum_m).to(device)
        terrain._last_cell = heights.shape[0] - 2  # The final sample belongs to the last cell.
        return terrain

    def contains(self, xy: torch.Tensor) -> torch.Tensor:
        """Return whether each point lies on or inside the outermost grid samples."""
        return (xy.abs() <= self.half_width_m).all(dim=-1)

    def _cell(self, xy: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Keep edge lookups safe for all inputs. Use contains() for the off-map flag.
        clamped = torch.nan_to_num(xy).clamp(-self.half_width_m, self.half_width_m)
        grid_xy = (clamped + self.half_width_m) / self.cell_m
        lower = grid_xy.to(torch.long).clamp(max=self._last_cell)
        east, north = lower.unbind(dim=-1)
        u, v = (grid_xy - lower).to(self._heights.dtype).unbind(dim=-1)
        sw = self._heights[north, east]
        se = self._heights[north, east + 1]
        nw = self._heights[north + 1, east]
        ne = self._heights[north + 1, east + 1]
        return u, v, sw, se, nw, ne

    def height(self, xy: torch.Tensor) -> torch.Tensor:
        """Return a bilinear height relative to the datum for each point."""
        u, v, sw, se, nw, ne = self._cell(xy)
        south = torch.lerp(sw, se, u)
        north = torch.lerp(nw, ne, u)
        return torch.lerp(south, north, v)

    def normal(self, xy: torch.Tensor) -> torch.Tensor:
        """Return the upward unit normal of the bilinear surface at each point."""
        u, v, sw, se, nw, ne = self._cell(xy)
        dh_de = torch.lerp(se - sw, ne - nw, v) / self.cell_m
        dh_dn = torch.lerp(nw - sw, ne - se, u) / self.cell_m
        normal = torch.stack((-dh_de, -dh_dn, torch.ones_like(dh_de)), dim=-1)
        return normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True)


class FlatGround:
    """An unbounded analytic plane at the supplied MSL datum."""

    name = "flat"
    half_width_m = float("inf")

    def __init__(self, datum_m: float = 0.0) -> None:
        self.datum_m = float(datum_m)
        # Hash the versioned analytic surface and its MSL datum for replay provenance.
        surface = f"airleague.FlatGround v1 datum_m={self.datum_m.hex()}"
        self.sha256 = hashlib.sha256(surface.encode("ascii")).hexdigest()

    def contains(self, xy: torch.Tensor) -> torch.Tensor:
        return torch.isfinite(xy).all(dim=-1)

    def height(self, xy: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(xy[..., 0])

    def normal(self, xy: torch.Tensor) -> torch.Tensor:
        zero = torch.zeros_like(xy[..., 0])
        return torch.stack((zero, zero, torch.ones_like(zero)), dim=-1)
