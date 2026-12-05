# GameEnv and observation throughput

At 4,096 lanes on an Apple M4 Max, the eager CPU rollout went from 742 to 620 ms per brain step, a 16.3% reduction and 1.20× throughput. Aero interpolation accounted for 477 ms of the baseline operator profile. Its generic advanced indexing repeatedly built design and channel indices for each interpolation corner. The ordered flight queries already cover each design and surface in table order, so they can gather corners directly from those rows.

## Workload and equivalence

- PyTorch 2.15.0, two CPU threads, 4,096 lanes, Blue Mountains heightmap, six truth decks, default LQR and Goal limiter, fitted quad with MLP #2, and auto-reset. Logging was disabled. Both observation builders and two default GRU `Brain.act` calls ran each brain step. The fixed-wing followed its launch course and the quad held its initial position. Goals were scripted and GRUs supplied inference measurements.
- The baseline was `c30ecd4`. Pool construction, three warmup steps, profiling, and trajectory comparison were outside the timed window. MPS wall times include a device synchronization at each edge of that window.
- With environment seed 17 and Torch seed 2026, 40 brain steps covered 400 physics ticks and 4,096 terminal lanes on each device. Both CPU and MPS matched all 327 recorded tensor fields bit for bit at every step. Those fields include fixed-wing and quad positions and velocities, rewards, events, truth and estimate outcomes, times, terminal snapshots, returned views, observation tokens, and GRU means. The deadline override of 300 ticks exercised auto-reset in this local rollout.

## Operator profile

One warmed brain step. `torch.profiler` CPU activity, with ATen calls attributed to the innermost module scope. Counts include nested calls and view operations. They measure host operators. This PyTorch build exposes CPU profiler activity and therefore provides no Metal or CUDA kernel counts.

| Module | CPU ops before → after | CPU self ms before → after | MPS host ops before → after |
| --- | ---: | ---: | ---: |
| Aero interpolation | 46,140 → 38,165 | 476.85 → 364.60 | 52,506 → 40,816 |
| Other aero evaluation | 18,450 → 17,700 | 43.52 → 37.34 | 18,768 → 18,003 |
| Fixed-wing body and measurements | 20,310 → 20,190 | 62.62 → 60.72 | 20,367 → 20,213 |
| LQR pilot | 3,310 → 3,310 | 14.26 → 14.03 | 2,990 → 2,990 |
| Fixed-wing Goal limiter | 661 → 661 | 1.55 → 1.52 | 734 → 734 |
| Fitted quad including MLP, plant, estimate | 15,760 → 15,760 | 65.70 → 63.67 | 15,100 → 15,100 |
| Rules and boundary proximity | 5,810 → 5,810 | 7.77 → 7.18 | 6,890 → 6,890 |
| Raw views | 651 → 578 | 2.10 → 1.96 | 1,322 → 1,160 |
| Observation tokens, both sides | 2,203 → 2,158 | 7.75 → 5.73 | 1,856 → 1,637 |
| GRU act, both sides | 408 → 408 | 21.57 → 23.02 | 278 → 278 |
| Deck assignment | 0 → 0 | skipped in timed CPU step | 156 → 38 |
| **Whole profiled step** | **116,408 → 107,445** | **711.9 → 587.6** | **126,553 → 113,445** |

The largest CPU ops were advanced indexing (342.6 ms), multiplication (49.4 ms), `where` (39.8 ms), sum (32.1 ms), and concatenation (24.1 ms). After the change the top ops were gather (229.2 ms), multiplication (47.4 ms), `where` (38.8 ms), sum (31.2 ms), and concatenation (23.8 ms). Indexing fell to 16.4 ms. Positive self allocations summed to 2.50 GB before and 2.43 GB after, across all allocation events in the step. This is allocation volume. The values and weights for every interpolation corner still account for much of it.

MPS host `aten::copy_` self time fell from 73.0 to 2.1 ms. Views plus tokens fell from 72.9 to 2.9 ms of host self time. Synchronized wall time was 242.6 → 245.9 ms in the eight-step profile runs and 181.5 → 190.1 ms in a separate nine-step pass. These runs showed a host dispatch improvement and no end-to-end MPS speedup.

## Changes and CPU timings

| Cumulative revision | CPU wall ms per brain step | Change from preceding row |
| --- | ---: | ---: |
| Baseline | 741.7 | — |
| Ordered corner gather and cached grid widths | 619.6 | −122.1 ms |
| Shared aero trigonometry, cached deck/view constants, direct slot gather | 620.3 | +0.7 ms |
| Observation reuse | 620.5 | +0.2 ms |

Each row averages 12 warmed steps, run sequentially. The last two wall-time differences were below 0.2% and within run-to-run variation. The first before/after pass measured 721 and 627 ms. Lookup self time went from 476.9 to 385.5 ms with the interpolation change alone, and its operator count fell from 46,140 to 38,467.

- The fallback interpolation path gathers the same corners and preserves weight multiplication and summation order. The grouped surface query already handles all surfaces together. Grid widths and corner selection masks are constant.
- The wind basis reuses sine and cosine values. Fixed-wing measurement reuses its computed air angles in rigid-body dynamics. The four RK4 evaluations are sequential because each stage consumes the preceding derivative.
- Deck registration computes trim climb rate, contact radius, and one-hot layout once per design. Views clone the gathered values before slots can change on reset. The environment materializes its terrain-fan coordinates once.
- The observation builder reuses heading rotations and the latest telemetry validity mask. It skips zero-width history padding, creates scalar features on-device, and transfers the packed action-normalization constants with a non-blocking copy.
- Full-batch reset skips index compaction. In device auto-reset, selecting row IDs up front lets deck assignment write directly into the slot buffers. On CPU the no-terminal fast path skips reset, so the one-step steady CPU profile omits this cost. MPS exercises assignment each profiled step.

## Synchronization and CUDA follow-up

- The steady CPU profile had three scalar reads before and one after. The remaining read is the CPU-only check that skips an empty auto-reset. The other two came from computing layout one-hot features in raw views. The MPS host traces had zero `item`, `_local_scalar_dense`, or `nonzero` records. The original view coordinates and observation constants used small host-to-device scalar and list conversions.
- Explicit partial reset compacts its supplied mask and explicit design registration validates inputs on the host. Those operations occur at the explicit reset boundary. Device auto-reset retains fixed shapes. Optional episode logging transfers finished records to the host in the writer thread.
- Normal CUDA aero evaluation already has a Triton lookup path. The direct corner gather primarily benefits CPU, MPS, and the PyTorch fallback on CUDA. CUDA should benefit from fewer small elementwise dispatches, fewer observation transfers, and lower deck assignment traffic. Actual CUDA kernel counts and timings require a CUDA profile.
- The build-time surrogate ensemble is upstream of the per-tick tables. Reducing its members would affect deck registration and model gate calibration. Time deck construction separately to evaluate any such proposal.
- For the rollout owner, profile both map batches and the recurrent group dispatch separately. The group selector currently slices the raw view tree along with the actor tensors. Compact the input for neural brains before grouping and keep raw views available to callers that use them. A batched actor call can group compatible weights and recurrent shapes and scatter one result per lane. Pass one shared critic tensor to both observation consumers when both require it. Sweep 4,096, 8,192 and 16,384 lanes per map while reporting collector wall time and peak device memory. Keep the number of environments and the number of simulated ticks explicit in each comparison.

## Running the benchmark

From the repository root after environment setup and checkpoint assembly:

```bash
uv run --no-sync python -m sim.bench --device cpu --n 4096 --fitted-quad
uv run --no-sync python -m sim.bench --device mps --n 4096 --fitted-quad
uv run --no-sync python -m sim.bench --device cuda --n 4096 --fitted-quad --compile-physics
```

The CLI times `GameEnv.step`. The profile above adds observations and GRU inference. The experimental flag compiles the fixed-wing tick through `torch.compile` on CUDA, with a static lane shape and a full graph. Programmatic callers can pass `compile_physics=True` to `GameEnv`. CPU and MPS use eager execution. The default is eager. The backend is recorded in manifests and passed to replay when enabled. CUDA graph capture and compiled-path CUDA trajectory equivalence remain open.

A separate 32-lane CPU diagnostic forced compilation for 400 physics ticks. The Dynamo eager backend traced the entire tick and matched every field bit for bit. Inductor matched done flags, truth outcomes, reasons and tick counters exactly. Its maximum absolute differences were 0.0000153 m in fixed-wing position, 0.00000763 m/s in fixed-wing velocity, and 0.0000000108 in reward. Quad positions and velocities matched exactly. The short three-step timing was 62.8 ms eager and 24.7 ms compiled after warmup. Native compilation required the arm64 Command Line Tools compiler and its SDK sysroot to resolve the local compiler launch and standard-library header failures.

No new model bounds or `OPEN` config values were introduced.

## CUDA verification on aether (PERFC)

**GO to commit with eager execution as the default.** The eager CUDA path matched the baseline bit for bit at both lane counts and reduced mean brain-step latency by 35.4% at 1,536 lanes and 30.2% at 8,192 lanes on the shared RTX 3090. Keep `--compile-physics` experimental and opt-in.

Baseline was local HEAD `8103bdd`. Both isolated copies used the same runtime dependencies and assets, including the S24 reward table. Only the candidate received the 11 uncommitted performance files. The workload used PyTorch `2.15.0+cu132`, Triton `3.9.0`, the Blue Mountains heightmap, six truth decks, the default LQR and Goal limiter, the fitted quad with MLP #2, and auto-reset. Each brain step included both observation builders, two seeded GRU inference calls, and `GameEnv.step` with scripted Goals. Logging was off. The Triton lookup remained active throughout.

| Lanes | Baseline ms/step (range) | Candidate ms/step (range) | Latency reduction | Peak CUDA allocation, baseline → candidate |
| ---: | ---: | ---: | ---: | ---: |
| 1,536 | 333.7 (321.3–346.1) | 215.5 (212.4–218.6) | 35.4% (1.55× throughput) | 557.1 → 395.7 MiB |
| 8,192 | 399.8 (349.2–450.4) | 279.2 (274.1–284.3) | 30.2% (1.43× throughput) | 2,397.6 → 1,521.3 MiB |

Each revision ran two 12-step timing windows per lane count after three warmup steps. Run order was baseline, candidate, candidate, baseline. The second pair reversed lane order. Each timed window began and ended with a CUDA synchronization. GPU utilization was at least 99% in 60 of 71 two-second samples during the timing sequence. The ranges reflect shared-GPU wall times.

Parity used environment seed 17 and Torch seed 2026. At each lane count, all 76 initial view tensors and all 327 recorded tensor fields per step matched over 40 brain steps (400 physics ticks). The 300-tick deadline ended and reset every lane. Comparisons used raw tensor bytes at 1,536 lanes and a SHA-256 digest per tensor at 8,192 lanes. Done flags, rewards, terminal snapshots, both observation token sets, and both GRU means matched exactly.

The opt-in CUDA compiler completed a separate 40-step comparison against candidate eager at 32 lanes, including all 32 resets. Done flags, events, outcomes, reasons, and tick counters matched exactly. The largest fixed-wing truth differences were 0.0000610 m in position and 0.0000219 m/s in velocity. Quad truth position and velocity matched exactly. The maximum absolute reward difference was 0.0000000186. This diagnostic establishes small-batch execution and quantifies drift. The two timing rows above measure eager execution.

**`SIM_VERSION` stays `0.1.0-dev`.** The verified default eager path needs no bump. The observation feature hash also matched, and the candidate loaded a synthetic GRU checkpoint saved by the baseline with simulator-version checking enabled. `sim/version.py` adds `physics_backend: torch.compile` to the manifest only for compiled runs, and replay reads that field to select the backend on CUDA.

The isolated runtime copies and raw logs are in `aether:~/airleague-perf/`. The training checkout was left untouched.
