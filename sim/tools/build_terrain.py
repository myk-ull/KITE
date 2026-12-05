"""Offline builder for the Blue Mountains and flat terrain assets."""

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import rasterio
import torch
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "sim" / "terrain"
CACHE = ROOT / "runs" / "terrain-cache"  # runs/ is git-ignored.
TILE = "Copernicus_DSM_COG_10_S34_00_E150_00_DEM"
SOURCE_URL = f"https://copernicus-dem-30m.s3.amazonaws.com/{TILE}/{TILE}.tif"
CREDIT = (
    "Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 "
    "provided under COPERNICUS by the European Union and ESA"
)
LON_LAT_CRS = "EPSG:4326"
UTM_CRS = "EPSG:32756"  # WGS 84 / UTM zone 56S, plan-sim §8.5.
VERTICAL_CRS = "EPSG:3855"  # Source heights above the EGM2008 geoid, Copernicus DEM Product Handbook.
CELL_M = 30.0  # Nominal Copernicus GLO-30 resolution (1 arc-second source posting).
SEARCH_BOUNDS = (150.25, -33.76, 150.35, -33.68)  # Job A Katoomba / Leura / Jamison Valley, W/S/E/N.
FOOTPRINT_HALF_M = 85.0  # Quad box, plan-sim §8.2 and §8.5.
MAX_FOOTPRINT_RELIEF_M = 15.0  # Quad's lowest band height, plan-sim §8.5. Strict upper bound.
RELIEF_RADIUS_M = 2000.0  # Job A site ranking within 2 km.
CANDIDATE_COUNT = 5  # Job A shortlist size.
DEFAULT_HALF_WIDTH_M = 6000.0  # Job A provisional crop while plan-sim S4/S5 remain open.


@dataclass(frozen=True)
class Candidate:
    row: int
    col: int
    lat: float
    lon: float
    datum_m: float
    footprint_relief_m: float
    nearby_relief_m: float


def download_tile() -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    tile = CACHE / f"{TILE}.tif"
    if not tile.exists():
        with TemporaryDirectory(dir=CACHE) as temp_dir:
            partial = Path(temp_dir) / tile.name
            with urlopen(SOURCE_URL) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
                length = response.headers.get("Content-Length")
                if length is not None and output.tell() != int(length):
                    raise OSError(f"Incomplete download of {SOURCE_URL}")
            partial.replace(tile)
    return tile


def project_dem(tile: Path, pad: int) -> tuple[np.ndarray, float, float]:
    """Warp the search region and its padding onto a shared 30 m UTM lattice."""
    west, south, east, north = transform_bounds(LON_LAT_CRS, UTM_CRS, *SEARCH_BOUNDS)
    first_col = math.floor(west / CELL_M) - pad
    first_row = math.floor(south / CELL_M) - pad
    last_col = math.ceil(east / CELL_M) + pad
    last_row = math.ceil(north / CELL_M) + pad
    heights = np.full((last_row - first_row + 1, last_col - first_col + 1), np.nan, dtype=np.float32)
    # GDAL places samples at pixel centres, so put the first pixel corner half a cell away.
    transform = from_origin((first_col - 0.5) * CELL_M, (last_row + 0.5) * CELL_M, CELL_M, CELL_M)
    with rasterio.open(tile) as source:
        reproject(
            source=rasterio.band(source, 1),
            destination=heights,
            dst_crs=UTM_CRS,
            dst_transform=transform,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    return heights[::-1], first_col * CELL_M, first_row * CELL_M


def find_candidates(heights: np.ndarray, west: float, south: float, pad: int) -> list[Candidate]:
    cols, rows = np.meshgrid(np.arange(pad, heights.shape[1] - pad), np.arange(pad, heights.shape[0] - pad))
    to_lon_lat = Transformer.from_crs(UTM_CRS, LON_LAT_CRS, always_xy=True)
    lon, lat = to_lon_lat.transform(west + cols * CELL_M, south + rows * CELL_M)
    lon_min, lat_min, lon_max, lat_max = SEARCH_BOUNDS
    in_bounds = (lon >= lon_min) & (lon <= lon_max) & (lat >= lat_min) & (lat <= lat_max)
    cols, rows, lon, lat = cols[in_bounds], rows[in_bounds], lon[in_bounds], lat[in_bounds]

    footprint_cells = math.ceil(FOOTPRINT_HALF_M / CELL_M)
    offsets = np.arange(-footprint_cells, footprint_cells + 1)
    patches = heights[rows[:, None, None] + offsets[:, None], cols[:, None, None] + offsets]
    inside = np.abs(offsets * CELL_M) <= FOOTPRINT_HALF_M
    # A bilinear patch attains its extrema at the corners of its intersection with the footprint.
    # Evaluate those corners, including the exact ±85 m boundaries between grid samples.
    sample_m = np.r_[-FOOTPRINT_HALF_M, offsets[inside] * CELL_M, FOOTPRINT_HALF_M]
    sample_cells = sample_m / CELL_M + footprint_cells
    lower = np.floor(sample_cells).astype(int)
    upper = np.minimum(lower + 1, offsets.size - 1)
    weight = sample_cells - lower
    along_east = patches[..., lower] * (1.0 - weight) + patches[..., upper] * weight
    footprint = along_east[:, lower, :] * (1.0 - weight[:, None]) + along_east[:, upper, :] * weight[:, None]
    footprint_relief = np.ptp(footprint, axis=(1, 2))

    radius_cells = math.ceil(RELIEF_RADIUS_M / CELL_M)
    dy, dx = np.mgrid[-radius_cells : radius_cells + 1, -radius_cells : radius_cells + 1]
    circle = (dx * CELL_M) ** 2 + (dy * CELL_M) ** 2 <= RELIEF_RADIUS_M**2
    dy, dx = dy[circle], dx[circle]
    candidates = []
    for index in np.flatnonzero(footprint_relief < MAX_FOOTPRINT_RELIEF_M):
        row, col = int(rows[index]), int(cols[index])
        nearby_relief = float(np.ptp(heights[row + dy, col + dx]))
        if math.isfinite(nearby_relief):
            candidates.append(
                Candidate(
                    row,
                    col,
                    float(lat[index]),
                    float(lon[index]),
                    float(np.median(patches[index][np.ix_(inside, inside)])),
                    float(footprint_relief[index]),
                    nearby_relief,
                )
            )
    candidates.sort(key=lambda candidate: (-candidate.nearby_relief_m, candidate.footprint_relief_m))
    if len(candidates) < CANDIDATE_COUNT:
        raise ValueError(f"Only {len(candidates)} marker origins pass the footprint and coverage checks")
    return candidates[:CANDIDATE_COUNT]


def write_candidates(candidates: list[Candidate]) -> None:
    lines = [
        "# Blue Mountains marker candidates",
        "",
        (
            f"Origins are on the {CELL_M:g} m UTM grid inside the search box. Each footprint has less than "
            f"{MAX_FOOTPRINT_RELIEF_M:g} m of bilinear relief within ±{FOOTPRINT_HALF_M:g} m. Ranking is by "
            f"grid-sample height range within {RELIEF_RADIUS_M / 1000:g} km, then by lower footprint relief."
        ),
        "",
        "| Rank | Latitude | Longitude | Datum (m EGM2008) | Footprint relief (m) | Relief within 2 km (m) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, candidate in enumerate(candidates, start=1):
        lines.append(
            f"| {rank} | {candidate.lat:.6f} | {candidate.lon:.6f} | {candidate.datum_m:.2f} | "
            f"{candidate.footprint_relief_m:.2f} | {candidate.nearby_relief_m:.2f} |"
        )
    lines.extend(("", "Rank 1 is shipped as `blue_mountains`.", ""))
    (OUTPUT / "candidates.md").write_text("\n".join(lines), encoding="utf-8")


def write_site(name: str, heights: np.ndarray, metadata: dict) -> None:
    heights = np.ascontiguousarray(heights, dtype=np.float32)
    manifest = {
        **metadata,
        "name": name,
        "cell_m": CELL_M,
        "grid_shape": list(heights.shape),
        "sha256": sha256(heights.astype("<f4", copy=False).tobytes()).hexdigest(),
    }
    pt_path = OUTPUT / f"{name}.pt"
    json_path = OUTPUT / f"{name}.json"
    torch.save({**manifest, "heights": torch.from_numpy(heights)}, pt_path)
    json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"{name}: datum {manifest['datum_m']:.2f} m, {heights.shape[0]} × {heights.shape[1]} at {CELL_M:g} m, "
        f".pt {pt_path.stat().st_size:,} bytes, .json {json_path.stat().st_size:,} bytes"
    )


def build(half_width_m: float) -> None:
    crop_cells = math.ceil(half_width_m / CELL_M)
    pad = max(crop_cells, math.ceil(RELIEF_RADIUS_M / CELL_M))
    heights, west, south = project_dem(download_tile(), pad)
    candidates = find_candidates(heights, west, south, pad)
    best = candidates[0]
    cropped = heights[
        best.row - crop_cells : best.row + crop_cells + 1,
        best.col - crop_cells : best.col + crop_cells + 1,
    ]
    if not np.isfinite(cropped).all():
        raise ValueError("Blue Mountains crop extends outside the source tile's valid data")

    common = {
        "origin_utm": [west + best.col * CELL_M, south + best.row * CELL_M],
        "origin_latlon": [best.lat, best.lon],
        "crs": UTM_CRS,
        "half_width_m": crop_cells * CELL_M,
        "resolution_m": CELL_M,
        "footprint_half_width_m": FOOTPRINT_HALF_M,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_site(
        "blue_mountains",
        cropped,
        {
            **common,
            "datum_m": best.datum_m,
            "source": SOURCE_URL,
            "source_resolution_arcsec": 1,  # Copernicus GLO-30 product specification.
            "vertical_crs": VERTICAL_CRS,
            "surface_model": "DSM incl. vegetation",
            "footprint_relief_m": best.footprint_relief_m,
            "relief_within_2km_m": best.nearby_relief_m,
            "credit": f"produced using {CREDIT}; all rights reserved.",
        },
    )
    write_site(
        "flat",
        np.zeros_like(cropped),
        {
            **common,
            "datum_m": 0.0,  # Job A synthetic fallback datum.
            "source": None,
            "source_resolution_arcsec": None,
            "vertical_crs": None,
            "surface_model": "synthetic flat ground",
            "footprint_relief_m": 0.0,
            "relief_within_2km_m": 0.0,
            "credit": None,
        },
    )
    write_candidates(candidates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--half-width-m",
        type=float,
        default=DEFAULT_HALF_WIDTH_M,
        help="Map half-width in metres, rounded up to a grid interval (default: %(default)g).",
    )
    args = parser.parse_args()
    if not math.isfinite(args.half_width_m) or args.half_width_m < FOOTPRINT_HALF_M:
        parser.error(f"--half-width-m must be finite and cover the ±{FOOTPRINT_HALF_M:g} m quad footprint")
    build(args.half_width_m)


if __name__ == "__main__":
    main()
