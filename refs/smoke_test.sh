#!/bin/bash
# Runs a 2 s hover (motor level and, where supported, setpoint level) through every reference adapter, prints the
# final position/attitude, then checks rotation sign conventions agree across sims. See refs/README.md.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/gpd/.venv/bin/python" "$HERE/smoke_test.py" "$@"
