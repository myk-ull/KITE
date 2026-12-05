# airleague

Hackathon repo (Sat 5 Dec). Fixed-wing airframes and their flight policies co-designed by adversarial self-play,
trained on a GPU from an airframe surrogate, then flown for real: a Crazyflie against a Tello that replays a
simulated fixed-wing flight.

The plan, every task in order, owners and gates: [docs/plan-tasks.md](docs/plan-tasks.md).

## Layout

```
airleague/
├── fixedwing/    the plane: 6-DOF physics flying aerodeck's flight models + its low-level pilot
├── quadcopter/   the quad in sim: how the real Crazyflie + MLP #2 responds to a Goal
├── sim/          the game: one fixed-wing + one quad per env, batched on GPU; rules, outcome, rewards
├── train/        RL: league/ (imitation + self-play), evals/, codesign/ (airframe evolution), ops/ (GPUs)
├── policy/       observations, brains, teachers: shared by train/ and the real drones
├── real/         the hardware: crazyflie/, tello/, live/ (stage process), logs/ (Alloy)
├── contracts/    the shared message formats and coordinate frames (frozen first)
├── aerodeck/     the airframe surrogate (built; fixedwing/ uses it)
├── viz/          the screen
└── docs/  pitch/  refs/  external/cfsim
```

| Folder | Owner | What it is |
|---|---|---|
| `fixedwing/` | Michael | Plane physics + low-level pilot (Goal → surfaces + throttle) |
| `aerodeck/` | Michael | Design vector → flight model (surrogate + GPU runtime) |
| `policy/` | Michael | Observation builder, brains (GRU / transformer), teachers |
| `contracts/` | Michael | Shared messages, frames, `goal_guard()`, log schema |
| `train/codesign/` | Michael | Airframe population and its evolution loop |
| `sim/` | Teammate B | The game environment |
| `train/` (rest) | Teammate B | League, evals, GPU ops |
| `quadcopter/` | Ethan | Quad response model for the sim |
| `real/crazyflie/`, `real/live/`, `real/logs/` | Ethan | Crazyflie bridge, stage process, logs |
| `external/cfsim` | Ethan | Ethan's cfsim repo, committed in (git subtree): Crazyflie stack, MLP #2, deploy runner |
| `real/tello/` | Teammate A | Tello link, `TelloTrack`, choreography |
| `viz/` | Teammate A | Live view, replays, airframe gallery, nines chart |
| `docs/`, `pitch/`, `refs/` | Michael | Plans and specs; deck and research; reference data |

Each folder's README says what it owns, its public API and what it may import. Same table: [OWNERS.md](OWNERS.md).

Who imports whom (everything may also import `contracts`):
- `fixedwing` ← `aerodeck`
- `sim` ← `fixedwing`, `quadcopter`
- **`train`** ← `sim`, `policy`, `fixedwing`, `quadcopter`, `aerodeck`: where training folds together
- **`real`** ← `policy`, `external/cfsim`: where the stage folds together
- `viz` reads run files and the live stream only

## How we avoid stepping on each other

1. **One owner per folder.** Only the owner, and Codex jobs they run, edit it. Need a change elsewhere? Ask its owner.
2. **Folders talk only through `contracts/` and each other's `api.py`.** Never import another folder's internals.
3. **`contracts/` changes need all four owners' approval** and a `CONTRACT_VERSION` bump.
4. **Branches**: `<name>/<topic>`, short-lived, merged into `main` by pull request. `main` must always pass
   `uv run pytest`. Pull `main` often.
5. **Codex writes the code**; owners drive and review it. Specs change before code does.
6. **No data in git**: datasets, checkpoints and flight logs live on aether, Antioch or in `runs/` (ignored);
   `train/ops/paths.md` says where. Exception: cfsim's trained models and flight logs stay in `external/cfsim`.

## Setup

`external/cfsim` is a copy of [ethzo/cfsim](https://github.com/ethzo/cfsim) `main` (git subtree, squashed). Ethan edits it here like any other folder; to pull new commits from his repo:

```bash
git subtree pull --prefix=external/cfsim https://github.com/ethzo/cfsim main --squash
```

Clone and install:

```bash
git clone https://github.com/myk-ull/airleague
```

```bash
uv sync --extra aero --extra data --extra dev
```

Add `--extra crazyflie` on the laptop that flies the Crazyflie. GPU hosts install the CUDA build of torch that
matches their driver (`train/ops/`).

## AI tools used
- **OpenAI Codex** (`gpt-6.2-sol`, ultrafast tier): wrote most of the code from written specs (simulator, aero
  surrogate runtime, safety layer, co-design, viewers, figures, deck animation).
- **Claude Code** (Claude Opus 5.5): planning, specs, orchestration and review; wrote the league training slice
  (behaviour cloning, league runs, the PPO trust-region fix, the in-league airframe policy) where Codex declined
  collision-objective training for hardware.
- **NVIDIA RTX Pro 6000 on Antioch** and an RTX 3090 for training; the Crazyflie and Tello for the stage demo.

Mocked or illustrative parts (labelled): the counters on the core-loop slide are illustrative; the Tello replays a
sim path open-loop; there is no physical contact on stage (0.5 m guard).
