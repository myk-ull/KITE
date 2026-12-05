# AGENTS.md: how agents work in airleague (read first, every agent: Codex, Claude, anyone)

Hackathon build, Sat 5 Dec 2026. These are the user's standing calls; they override defaults.

## Who does what
- **All code is written by Codex.** Claude plans, writes specs and briefs, orchestrates and reviews. Claude does not
  hand-write module code; it sends the work to Codex.
- **Codex runs on `gpt-6.2-sol` with the ultrafast service tier whenever the model offers it**:
  ```bash
  codex exec -m gpt-6.2-sol -c service_tier='"ultrafast"' -c model_reasoning_effort='"high"' -C /path/to/airleague "<brief>"
  ```
  (verified working on 2026-12-05). If a model has no `ultrafast` tier, use `priority` (Fast). Let Codex decide
  implementation and ML training details; briefs give goals, interfaces, budgets and acceptance, not recipes.
- **Codex boundary (observed 2026-12-05):** Codex (gpt-6.2-sol) declines to run training that optimises the quad policy
  to physically collide with another aircraft when that policy is meant for real hardware, even with a stage proximity
  guard (job X, three attempts). The user's call: Claude takes over that slice (league training: G1 calibration, BC,
  league runs) and Codex keeps everything else. Do not reword briefs to get around a refusal; route the slice to Claude.
  It also declines sim-to-real transfer checks for the quad (job AD: it did checkpoint provenance and flight analysis,
  not plant replay or command parity); route those to Claude too.
- Several Codex jobs may run in parallel in one working tree: each brief names the files that job owns; jobs do not
  run state-changing git commands; the orchestrator commits.

## Speed
- **No tests during the hackathon**: do not write test files, do not run test suites. Running the code once end to
  end to show it works is fine.
- **Run long commands in the background and keep working**; never block waiting on a build, a download, a GPU job
  or a sync. Use watchers or notifications to see when they finish.

## Engineering rules
- **Root cause, not surface patches** (user rule): when something fails, isolate it and find out why before changing
  anything (test the component alone, watch replays, read the numbers). Fix the cause; never hide a symptom with a
  tweak, clamp, threshold or retry. Say what the root cause was.
- **Do not change the game's high-level structure** (user rule): roles, scale, reach / tag / no-go radii, structural
  limits, terminations, what each side controls, the two-tier control structure. Do not balance the game unless the
  brief says so; report imbalance with numbers instead.
- **No arbitrary caps.** Every bound names its source: physics, a real part's datasheet, a published standard, the
  aircraft class, a real hardware limit, or a decision in `docs/plan-tasks.md` / a spec. No source → it is an open
  decision in config, marked `OPEN`, never an invented number. Mark estimates as estimates.
- **Neutral framing.** The vehicles are "the fixed-wing" and "the quad"; the fixed-wing **reaches** the marker, the
  quad **tags** the fixed-wing. No attacker/defender or military language in code, specs or docs.
- **GPU training stack is PyTorch**: everything in a simulation or training loop is batched torch on `device`
  (Antioch RTX Pro 6000, aether RTX 3090, Mac CPU). No numpy, numba or per-environment Python loops in `reset`/`step`;
  runtime code does not import cfsim or numba (they do not run on Antioch). Offline tools may use numpy.
- **Everything needed to reproduce goes in git** (terrain heightmaps, the deployed surrogate checkpoint as parts in
  `aerodeck/checkpoints/`, design banks), so every dev machine and GPU host gets the same inputs from a clone.
  Large raw datasets stay on aether.
- One owner per folder; folders meet only through `contracts/` and each other's `api.py` (README.md).

## Hosts
- `ssh aether`: RTX 3090, venv `~/aerodeck-venv`, aerodeck data in `~/cfsim-aerodeck/data`. The Mac→aether uplink is
  slow (~0.5 MB/s): rsync code only, never upload checkpoints (aether already has them).
- Antioch: the CLI is `antioch-sim` (in pyproject; never `antioch-py`). On a fresh clone run once
  `uvx --from antioch-sim antioch setup` (browser sign-in, stores uv's token for Antioch's package index; without it
  `uv sync` can stop at 401). Workflows are not enabled for our org, so GPU work uses a session project:
  `uv run antioch init` → `uv run antioch session new` (paid GPU until released) → `uv run antioch service exec --
  python -m ...`; release the session when done. No Isaac Sim.

## Where things are
Index of all docs: `docs/README.md`. Plan and decisions: `docs/plan-tasks.md`. Specs: `docs/plan-sim.md` (simulator),
`docs/plan-aerodeck.md` (airframe surrogate), `docs/plan-quad.md` (quad model), `docs/plan-tello.md`. Layout and owners: `README.md`, `OWNERS.md`.
