# airleague

Hackathon repo (Sat 5 Dec). Fixed-wing airframes and their flight policies co-designed by adversarial self-play,
trained on a GPU from an airframe surrogate, then flown for real: a Crazyflie against a Tello that replays a
simulated fixed-wing flight.

The plan, every task in order, owners and gates: [docs/plan-tasks.md](docs/plan-tasks.md).

## Modules and owners

| Module | Owner | What it is |
|---|---|---|
| `contracts/` | Michael | Shared messages, frames, `goal_guard()`, log schema. **Frozen first** |
| `aerodeck/` | Michael | Design vector → aero deck (surrogate + GPU runtime) |
| `brain/` | Michael | The 10 Hz policy both sides use |
| `fwpilot/` | Michael | Fixed-wing low level: Goal → surfaces + throttle |
| `codesign/` | Michael | Design distribution and the co-design outer loop |
| `sim/` | Teammate B | Batched PyTorch game environment |
| `sensing/` | Teammate B | Radar corruption and observation tokens (sim and real) |
| `teachers/` | Teammate B | Scripted experts (warm start, anchors, first real flight) |
| `league/` | Teammate B | Imitation, self-play league, anchor panel, async evals |
| `ops/` | Teammate B | Antioch and aether launch, sync, paths |
| `crazyflie/` | Ethan | Quad model, Crazyflie bridge, calibration |
| `datalog/` | Ethan | One log format for sim and real, Alloy export |
| `live/` | Ethan | The stage process: both drones + brain |
| `tello/` | Teammate A | Tello link, `TelloTrack`, choreography |
| `viz/` | Teammate A | Screen: live view, replays, gallery, nines chart |
| `pitch/`, `docs/` | Michael | Deck and research; plans and specs |
| `external/cfsim` | Ethan | Submodule: Crazyflie stack, MLP #2, deploy runner |
| `refs/` | Michael | Reference data aerodeck reads (APC propeller files, anchor sources) |

Each folder's README says what it owns, its public API, and what it may import. Full table: [OWNERS.md](OWNERS.md).

## How we avoid stepping on each other

1. **One owner per top-level folder.** Only the owner, and Codex jobs they run, edit it. Need a change elsewhere?
   Ask its owner.
2. **Modules talk only through `contracts/` and each other's `api.py`.** Never import another module's internals.
3. **`contracts/` changes need all four owners' approval** and a `CONTRACT_VERSION` bump.
4. **Branches**: `<name>/<topic>`, short-lived, merged into `main` by pull request. `main` must always pass
   `uv run pytest`. Pull `main` often.
5. **Codex writes the code**; owners drive and review it. Specs change before code does.
6. **No data in git**: datasets, checkpoints and flight logs live on aether, Antioch or in `runs/` (ignored);
   `ops/paths.md` says where.

Who imports whom (everything also imports `contracts`):
- `fwpilot`, `codesign` ← `aerodeck`
- `sim` ← `aerodeck`, `fwpilot`, `codesign`, `sensing`, `crazyflie` (`QuadModel` only)
- `teachers` ← `sensing`
- **`league`** ← `sim`, `brain`, `teachers`, `codesign`: where training folds together
- **`live`** ← `sensing`, `brain`, `teachers`, `crazyflie`, `tello`, `datalog`: where the stage folds together
- `viz` reads files and the live stream only

## Setup

```bash
git clone --recurse-submodules <repo-url>
```

```bash
uv sync --extra aero --extra data --extra dev
```

Add `--extra crazyflie` on the laptop that flies the Crazyflie. GPU hosts install the CUDA build of torch that
matches their driver (`ops/`).
