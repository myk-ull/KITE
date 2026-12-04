# Closed-loop comparison

Base commit `81d7d63d7bf8c6cba23931bd498ca10f83e15393`

Python source SHA-256 `74fdd80c02c1167f90ba88948918db519b2260806ea09b8f7d0e1ca144301fec`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.closed_loop --data data/tune2 --checkpoint data/tune2/production-pilot.pt --device cuda --split test_corner --designs 128 --limit 4 --output data/tune2/production-closed-test_corner.md`

Split `test_corner`, 30 s, integration step 0.02 s.
Starting state, trim inputs and LQR are shared and come from the true deck.

- tested = 4
- eligible = 10
- finite = 4
- true outside = 0
- pred outside = 1
- final position p95 m = 548.129
- peak position p95 m = 548.129
- final velocity p95 ms = 18.252
- peak attitude p95 deg = 179.16
