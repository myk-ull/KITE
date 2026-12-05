# Fixed-wing design bank gallery

[Contact sheet](gallery.png) · [Interactive 3D viewer](viewer.html)

The bank at `fixedwing/bank/bank_v0.pt` contains 32,714 rows at 1.1117 kg/m³. The gallery draws from
32,714 rows that pass every stored gate. The bank SHA-256 is `97187a431163511f6ddb999244de824f6fe5bd9dba3c9978f5115c7f01c3ec16`.

The gallery shows each present family's lower median by main-wing span and an extreme from its remaining
rows. It also shows two seeded random rows and, where needed, bank-wide extremes from the remaining
rows. Wing loading uses standard gravity, O2 analytic takeoff mass, and main-wing reference area.
Sweep is the absolute main-wing leading-edge angle. Design hashes break ties.

Each PNG uses its own scale. The individual PNGs include scale bars and show the estimated center of
gravity and neutral point using an AeroBuildup calculation at 16 m/s. The meshes
show the grammar's neutral airframe and control-surface patches. GLB coordinates are in meters with Y up.
Open `viewer.html` directly in a browser to orbit and zoom every model offline.

## Airframes

| Family | Design hash | Selection | Span (m) | Mass (kg) | Wing loading (N/m²) | Files |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Conventional | `4184fa1dbe56c54f` | Median span | 5.340 | 14.116 | 32.9 | [PNG](conventional-4184fa1dbe56c54f.png) · [GLB](conventional-4184fa1dbe56c54f.glb) |
| Conventional | `f10fd972a5be03da` | Largest span | 6.000 | 14.755 | 32.0 | [PNG](conventional-f10fd972a5be03da.png) · [GLB](conventional-f10fd972a5be03da.glb) |
| V-tail | `65d98e3a51c1f1d0` | Median span | 5.395 | 14.155 | 32.7 | [PNG](v-tail-65d98e3a51c1f1d0.png) · [GLB](v-tail-65d98e3a51c1f1d0.glb) |
| V-tail | `3db71c7dc5e5242c` | Highest wing loading | 1.103 | 1.192 | 115.3 | [PNG](v-tail-3db71c7dc5e5242c.png) · [GLB](v-tail-3db71c7dc5e5242c.glb) |
| Tailless | `d93b55cb641d394f` | Median span | 2.262 | 2.199 | 29.0 | [PNG](tailless-d93b55cb641d394f.png) · [GLB](tailless-d93b55cb641d394f.glb) |
| Tailless | `ed3cd27826f40a3c` | Most swept | 5.350 | 12.938 | 31.5 | [PNG](tailless-ed3cd27826f40a3c.png) · [GLB](tailless-ed3cd27826f40a3c.glb) |
| Tandem | `74a2a1f491b29f47` | Median span | 1.911 | 4.388 | 69.0 | [PNG](tandem-74a2a1f491b29f47.png) · [GLB](tandem-74a2a1f491b29f47.glb) |
| Tandem | `9a55df4588d3d785` | Smallest span | 1.545 | 3.891 | 86.2 | [PNG](tandem-9a55df4588d3d785.png) · [GLB](tandem-9a55df4588d3d785.glb) |
| Canard | `3aca0c879d1dc99c` | Median span | 0.740 | 1.621 | 190.3 | [PNG](canard-3aca0c879d1dc99c.png) · [GLB](canard-3aca0c879d1dc99c.glb) |
| Canard | `44583e965d4ca80d` | Smallest span | 0.498 | 1.694 | 209.8 | [PNG](canard-44583e965d4ca80d.png) · [GLB](canard-44583e965d4ca80d.glb) |
| Twin-fin | `f48722921662986b` | Median span | 2.642 | 2.869 | 60.1 | [PNG](twin-fin-f48722921662986b.png) · [GLB](twin-fin-f48722921662986b.glb) |
| Twin-fin | `f8de6c4d5dacacec` | Highest wing loading | 2.608 | 2.889 | 65.3 | [PNG](twin-fin-f8de6c4d5dacacec.png) · [GLB](twin-fin-f8de6c4d5dacacec.glb) |
| V-tail | `0a11274ec92df775` | Largest span across remaining bank | 6.000 | 13.881 | 31.5 | [PNG](v-tail-0a11274ec92df775.png) · [GLB](v-tail-0a11274ec92df775.glb) |
| Canard | `b131277e831ddff0` | Highest wing loading across remaining bank | 0.732 | 1.625 | 259.1 | [PNG](canard-b131277e831ddff0.png) · [GLB](canard-b131277e831ddff0.glb) |
| Tailless | `d88e1335ff670ec1` | Random sample | 2.247 | 1.994 | 35.7 | [PNG](tailless-d88e1335ff670ec1.png) · [GLB](tailless-d88e1335ff670ec1.glb) |
| V-tail | `62603bd79a58b1c8` | Random sample | 5.410 | 13.502 | 32.1 | [PNG](v-tail-62603bd79a58b1c8.png) · [GLB](v-tail-62603bd79a58b1c8.glb) |

## Regenerate

From the repo root, set up the Python environment with `uv sync --extra aero --extra data --extra dev`.
Use the exact bank identified above. The generator reads the design vectors and saved gate flags directly.
See the [design bank build instructions](../../../../fixedwing/bank/README.md) for how the bank was made.

```sh
uv run --no-sync --extra aero --extra data --with plotly==7.2.0 --with trimesh==5.2.2 python -m aerodeck.validate.bank_gallery --bank fixedwing/bank/bank_v0.pt --out aerodeck/validate/reports/bank_gallery --seed 0
```
