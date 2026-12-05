# Why the first rollout and the BC panel disagree

The comparison has a confirmed time-window bias. The first league update reports outcomes conditional on finishing within **6.4 simulated seconds**. The deterministic panel reports outcomes for **all starting lanes** through episode termination. At fixed-wing latent std 0.03525, the rollout had at least **75.2%** of its Blue Mountains starting episodes and **78.2%** of its flat starting episodes unfinished at the cutoff. These aggregates cannot establish how much of the remaining gap comes from sampled Goals or controller differences.

## Evidence

| Sample | Map | Finished episodes counted | Reached | Tagged | Mean time of counted episodes |
| --- | --- | ---: | ---: | ---: | ---: |
| BC panel, fixed-wing mode vs quad teacher | Blue Mountains | 64 | 35 (54.7%) | 17 (26.6%) | 12.10 s |
| BC panel, fixed-wing mode vs quad teacher | Flat | 64 | 28 (43.8%) | 24 (37.5%) | 12.39 s |
| First rollout, fixed-wing std 0.03525 | Blue Mountains | 508 | 46 (9.1%) | 453 (89.2%) | 4.92 s |
| First rollout, fixed-wing std 0.03525 | Flat | 447 | 43 (9.6%) | 383 (85.7%) | 4.93 s |

The 2,048 lanes per map and 64 brain steps come from aether's `runs/league-main/run_config.json`. The table uses the BC rows and the first league update immediately after the 0.03525 exploration announcement in the local aether logs. The unfinished counts are lower bounds because the completed counts can include later episodes in lanes that reset during the window. [BC panel](../results/2026-12-05/league_aether/evals.jsonl#L2), [training log](../results/2026-12-05/league_aether/training.log#L66).

`LeagueBatch.collect()` resets every lane at the start of **each** batch. It retains only rows with `done=True` for outcome reporting. When a lane finishes early, `GameEnv` starts another episode in that lane. Any episode still in progress at batch end is cut off by the next full reset. The optimizer uses a value bootstrap for the unfinished transition, but the same episode never supplies its later transitions to the next batch. The panel runs its fixed set of lanes through completion. The rollout window and its selection of finished episodes explain why its outcome frequencies cannot be read as full-episode rates. [Rollout collection](rollout.py#L28), [batch endpoint](rollout.py#L72), [panel loop](../evals/play.py#L50), [auto-reset](../../sim/env.py#L365).

The launch geometry gives an independent check. Even with a straight horizontal path at the simulator's 32 m/s envelope speed for all 6.4 seconds, the fixed-wing could reach only from a launch radius of at most **212.3 m** (7.5 m plus 32 m/s × 6.4 s). The configured launch range was 160–250 m. Replaying just the first reset's range draw on CPU put **859 of 2,048 starts (41.9%)** beyond this optimistic bound. Altitude change, slower trim and course corrections can only reduce the usable reach from this bound. [Speed and clock assumptions](../../docs/plan-sim.md#5-clock-requirement-4), [start range draw](../../sim/start.py#L69), [reset RNG](../../sim/env.py#L188).

## Other paths checked

- **10 Hz sampling.** Both aether BC files deserialize as GRUs and store latent std 1.0 in every channel. The league overrides std in memory before collection. The 0.03525 and 0.1 restarts logged different `reached` counts within the same window, but this is not a paired full-episode comparison. The reported BC error is a bounded-action RMS, while the league samples in pre-squash latent units. Its numeric value alone cannot establish the size of a resulting Goal perturbation. [BC objective](imitation.py#L53), [league std override](__main__.py#L316), [sampling](../../policy/brains.py#L95).
- **100 Hz residual and limiter.** The fixed-wing Goal enters the same limiter in `GameEnv.step()` before either pilot runs. The plain environment and `PilotMix` construct the same tuned LQR from `cfg.pilot` and `cfg.rules.max_load`. I inspected aether's `runs/pilot-zero/pilot.pt` on CPU. Its output weights and biases are exactly zero, stored authority is 0, and every channel has std 0.0497871. The league opens authority to 5%, yielding a pre-limit one-standard-deviation correction of about **0.249% of full actuator travel**. In a 640-tick standalone flight on flat truth design `48fb4ba1bd0d73d6`, the pure LQR and zero residual commands and positions matched exactly. With the default sampled residual on an otherwise identical lane, maximum position difference was **0.0184 m**, and all three lanes stayed within the model envelope at the endpoint. This was one scripted level flight with no quad. [Environment limiter](../../sim/env.py#L284), [pilot mix](residual.py#L44), [residual scaling](../../fixedwing/residual.py#L113), [initial authority](__main__.py#L146).
- **Grouping and teacher.** Both entry points call the same `teachers()` factory and construct fresh teachers with the same default configuration. The first update's pool contains the teacher and frozen BC only. Snapshots are added after that update. Group assignment partitions the lane indices, and collection uses those same indices to select tokens and place Goals back. Group membership and ordering stay fixed within the collection. The panel's teacher row and the league's mixed-opponent aggregate describe different populations. This finding is from source inspection. [Factory](common.py#L25), [pool](opponents.py#L23), [collection](rollout.py#L30), [snapshot timing](__main__.py#L224), [panel grouping](../evals/play.py#L24).
- **GRU reset and shaping.** On auto-reset, the returned views have tick 0 for reset lanes, while `done` and `info` describe the preceding terminals. `observe()` passes the episode-start bit into the GRU, which reinitializes each reset lane from its static token. A two-lane CPU probe matched the fresh hidden output exactly for the reset lane and produced memory counters `[1, 2]` for the reset and continuing lanes. Shaping is computed after the physics and outcome updates, so its scale cannot explain a fixed-policy flight difference during collection. The standalone panel uses a held-out bank and seed 2, while this league run uses the training bank and seed 0. [Views](../../sim/views.py#L214), [GRU](../../policy/brains.py#L207), [environment step](../../sim/env.py#L349), [panel bank](../evals/panel.py#L160), [training bank](__main__.py#L297).

## Proposed reporting patch

Expose the window length and the first-episode census beside the existing completed-episode summary. A report reader can then tell how many started, finished, remained unfinished, and reached the marker during that window. The first-episode counts exclude subsequent auto-reset episodes. The patch uses the existing terminal `done` and pre-reset `info["outcome"]` contract. It changes only reporting and preserves the existing aggregate keys for readers. `update_side()` is the sole in-tree caller of `collect()`.

```diff
--- a/train/league/rollout.py
+++ b/train/league/rollout.py
@@ -37,6 +37,8 @@
         metrics = torch.zeros((env.n, 2), dtype=torch.int64, device=env.device)
         tokens, actions, features, residuals, log_probs, values, rewards, terminals = ([] for _ in range(8))
         outcomes, episode_masks = [], []
+        first_finished = torch.zeros(env.n, dtype=torch.bool, device=env.device)
+        first_reached = torch.zeros_like(first_finished)
         for _ in range(steps):
             own_tokens = observe(views, SIDES[self.side])
             other = observe(views, SIDES[rival])
@@ -51,6 +53,8 @@
                 other_goal.index_copy_(0, indices, enemy_dist.goal(enemy_dist.mode()))
             goals = (goal, other_goal) if self.side == 0 else (other_goal, goal)
             views, reward, done, info = env.step(*goals, shaping_scale=shaping)
+            first_reached |= done & ~first_finished & (info["outcome"] == msg.REACHED)
+            first_finished |= done
             reward = reward[:, self.side]
             if self.policy.pilot is not None:
                 pilot_inputs, delta, pilot_log_prob, reference_kl, magnitude = self.pilot.drain()
@@ -84,8 +88,16 @@
             opponent.games += games
             opponent.wins += wins
         finished = torch.stack(outcomes)[torch.stack(episode_masks)]
+        completed, reached = torch.stack((first_finished.sum(), first_reached.sum())).tolist()
+        window = {
+            "duration_s": steps * env.cfg.clock.brain_dt,
+            "started": env.n,
+            "completed": completed,
+            "unfinished": env.n - completed,
+            "reached": reached,
+        }
         return Rollout(inputs, draws, torch.stack(log_probs), value, torch.stack(rewards), following,
-                       done, tokens.episode_start), finished
+                       done, tokens.episode_start), finished, window
 
 
 def merge_rollouts(rows):
@@ -112,6 +124,11 @@
     return {
         "optimizer": {name: float(value) for name, value in stats.items()},
         "mean_reward": float(rollout.reward.mean()),
-        "maps": {batch.env.terrain.name: summarize(row[1]) if len(row[1]) else {"episodes": 0}
-                 for batch, row in zip(batches, rows, strict=True)},
+        "maps": {
+            batch.env.terrain.name: {
+                **(summarize(finished) if len(finished) else {"episodes": 0}),
+                "first_episode_window": window,
+            }
+            for batch, (_, finished, window) in zip(batches, rows, strict=True)
+        },
     }
```

## Reproduce the launch-window check

From the repository root with the existing Python environment, run the command below. It draws only launch ranges on CPU.

```bash
uv run --no-sync python - <<'PY'
import torch
from fixedwing.api import SPEED_MAX
from sim.api import SimConfig
from sim.rng import EpisodeRNG

config = SimConfig()
lanes = torch.arange(2048)
rng = EpisodeRNG(0, lanes, torch.zeros_like(lanes))
rng.uniform(1)  # Reset draws the design before sampling the launch.
_, distance, _, _ = rng.uniform(4).unbind(-1)
ranges = config.start.range_min_m + distance * (config.start.range_max_m - config.start.range_min_m)
window_s = 64 * config.clock.brain_dt
max_radius = config.rules.reach_m + SPEED_MAX * window_s
print(window_s, max_radius, int((ranges > max_radius).sum()), len(lanes))
PY
```

## Open evidence

The existing noise-only aether job sent stdout through a pipeline to its launching session. The run directory contained its script but no durable result when checked. The contribution of fixed-wing Goal sampling to the full-episode gap remains unmeasured here. The standalone flight measures residual parity on one design and course. It does not measure paired-aircraft outcomes. No new `OPEN` configuration values or bounds.
