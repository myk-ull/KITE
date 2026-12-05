# Simulator tools

## Export Tello paths

From the repository root, pass episode directories or parent directories containing GameEnv recordings.

```bash
uv run --no-sync python -m sim.tools.export_tello \
  runs/close-search-v2/selected/episodes runs/check-v4/*/recorded
```

The exporter keeps the contiguous in-fence tail that ends at the recorded episode end. It preserves every
sample in that tail, including the terminal tick, and starts the clock at zero. The position and velocity rows
stay in game ENU so the Tello player applies the shared ×50 scale once. An episode that finishes outside the
fence appears in the skipped list. A one-point tail is exported and fails the player's two-point minimum.

By default, the output goes to `real/tello/alloy_hackathon_drone/trajectories/sim/`. Use `--output` for a separate
batch and `--config` for a measured room setup. `--lift GAME_M` explicitly adds a constant to fixed-wing Z and
records it in the header. The default offset is zero. Quad truth and closest approach describe the original
simulation. Both tracks use window-relative time, and `header.window_events` uses source episode time.

`summary.md` links the paths in ranked order. `summary.json` contains the player's original failure messages.
Provisional paths passed all available file checks. The report lists missing room measurements and the player's
flight setup items. Current GameEnv logs carry no evasion event, so `header.contains.evasion` is `null` for
those recordings. The measured 3D change in fixed-wing flight direction contributes to the interest score.
