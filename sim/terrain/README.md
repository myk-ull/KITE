# Simulator terrain

`blue_mountains.pt` is the terrain crop around the highest-ranked marker origin in the
[candidate shortlist](candidates.md). `flat.pt` is the same grid and horizontal reference with zero heights
and a zero datum. The matching JSON manifests contain all of the `.pt` metadata. The small derived assets
are kept in git under decision S12 in the [sim spec](../../docs/plan-sim.md).

## Rebuild

From the repository root:

```sh
uv sync --extra aero --extra data --extra dev --extra terrain
uv run --extra terrain python -m sim.tools.build_terrain
```

The builder downloads the Copernicus GLO-30 S34 E150 tile to `runs/terrain-cache/` on the first run.
It bilinearly reprojects the DSM, including vegetation and buildings, onto a 30 m UTM zone 56S
grid (`EPSG:32756`). The source elevations are in metres above the EGM2008 geoid (`EPSG:3855`).
[AWS Copernicus DEM registry](https://registry.opendata.aws/copernicus-dem/) · [Copernicus DEM specification](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM)

The search covers latitudes −33.76° through −33.68° and longitudes 150.25° through 150.35°.
For each grid point, the builder measures the bilinear relief within the ±85 m square quad footprint.
It keeps points with relief below 15 m and ranks them by the range of grid-sample heights in a 2 km radius,
breaking ties by lower footprint relief. The datum is the median of the grid samples whose centres lie
inside the chosen footprint.

The default 6 km half-width is provisional while `R0_max` and `t_max` are open. Section 8.2 calls for
`R0_max + 32 m/s × t_max`. The default covers about three minutes at 32 m/s before allowing for `R0_max`.
Set `--half-width-m` to rebuild for the configured arena. The builder rounds up to a whole grid interval.

## Coordinates and runtime

Each `.pt` stores absolute float32 heights. Rows increase north, columns increase east, and the centre
sample is at the marker's UTM origin. `origin_utm` is `[easting, northing]` in metres and `origin_latlon`
is `[latitude, longitude]` in degrees. `sha256` hashes the absolute samples as row-major little-endian
float32 bytes.

`Heightmap.load(path, device)` transfers a datum-relative grid to the requested device. It accepts
game-frame `[east, north]` positions in metres and returns height relative to the footprint datum,
which is the room floor at `z = 0`. The fixed-wing's altitude for `rho` is `terrain.datum_m + z`.
`height` and `normal` sample the nearest edge for finite out-of-bounds points. `contains` flags those points
and all non-finite positions. The stored `flat.pt` has the same finite extent as the DSM.
`FlatGround(datum_m)` provides an unbounded analytic plane when no file is needed.

## Credit

Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
