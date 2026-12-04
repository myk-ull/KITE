# Closed-loop comparison

Base commit `219c7b21943d52353e0cd4e423c1178297ffac78`

Python source SHA-256 `23ce950d92f7829bef12b94d06b9ae3283190e47ce07eb2f9ec11499ea188d13`

`/Users/michaelshen/Desktop/cfsim/.venv/bin/python -m aerodeck.validate.closed_loop --data aerodeck/validate/.work/synthetic --checkpoint aerodeck/validate/.work/mac-grid.pt --device cpu --designs 8 --toy-runtime`

Split `test_random`, 30 s, integration step 0.02 s.
Starting state, trim inputs and LQR are shared and come from the true deck.

- tested = 8
- eligible = 8
- finite = 8
- true outside = 0
- pred outside = 0
- final position p95 m = 470.712
- peak position p95 m = 470.712
- final velocity p95 ms = 5.81912
- peak attitude p95 deg = 173.453

## RTX 3090 synthetic canary

Base commit `219c7b21943d52353e0cd4e423c1178297ffac78`

Python source SHA-256 `f31f3c9bd70acd4bb1f339b577174314a8e2349f70faf4ab1ef9816dec7efd8d`

```sh
~/aerodeck-venv/bin/python -m aerodeck.validate.closed_loop \
  --data aerodeck/validate/.work/data/synthetic-4096 \
  --checkpoint aerodeck/validate/.work/data/gpu-grid.pt --device cuda \
  --toy-runtime --designs 8 --output aerodeck/validate/.work/data/closed-loop-gpu.md
```

Seven designs had eligible truth trim and an LQR. Six paired trajectories
remained finite over 30 s. One truth trajectory and one predicted trajectory
triggered an out-of-grid flag. Among finite pairs, final position divergence
p95 was 154.347 m, final velocity divergence p95 was 3.315 m/s, and peak
attitude divergence p95 was 37.630°. The 64-design AeroBuildup canary
comparisons are recorded in the acceptance report.
