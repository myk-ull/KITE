# Closed-loop comparison

Base commit `unavailable in this checkout`

Python source SHA-256 `3fece817e2434f3a72c6b9b535efbddac2ece227ca4188d3d9eb658fc2cdc1a5`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.closed_loop --data data/bulk1 --checkpoint data/bulk1/production.pt --device cuda --split test_random --designs 128 --limit 8 --output /home/aether/aerodeck-prod-reports/closed_loop_test_random.md`

Split `test_random`, 30 s, integration step 0.02 s.
Starting state, trim inputs and LQR are shared and come from the true deck.

- tested = 8
- eligible = 44
- finite = 8
- true outside = 1
- pred outside = 1
- final position p95 m = 232.567
- peak position p95 m = 232.567
- final velocity p95 ms = 7.45942
- peak attitude p95 deg = 131.779
