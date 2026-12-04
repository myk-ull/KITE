# Closed-loop comparison

Base commit `unavailable in this checkout`

Python source SHA-256 `3fece817e2434f3a72c6b9b535efbddac2ece227ca4188d3d9eb658fc2cdc1a5`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.closed_loop --data data/bulk1 --checkpoint data/bulk1/production.pt --device cuda --split test_canard --designs 128 --limit 8 --output /home/aether/aerodeck-prod-reports/closed_loop_test_canard.md`

Split `test_canard`, 30 s, integration step 0.02 s.
Starting state, trim inputs and LQR are shared and come from the true deck.

- tested = 8
- eligible = 37
- finite = 5
- true outside = 0
- pred outside = 3
- final position p95 m = 562.365
- peak position p95 m = 562.365
- final velocity p95 ms = 1.36869
- peak attitude p95 deg = 66.0007
