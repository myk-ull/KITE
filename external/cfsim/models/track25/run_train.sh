#!/bin/sh
# MLP 2.5 training: MLP #2's recipe (teacher data -> BC -> DAgger) warm-started from MLP #2, markers up to 1.0 m/s,
# heights 0.3-3.5 m, turns up to 2.5 m/s^2 lateral and along the path, 5 m tall sim room.
set -e
cd "$(dirname "$0")/../.."
.venv/bin/python -m train.track_train --init mlp2 --dir models/track25 --rounds 2 \
    --max-speed 1.0 --z-max 3.5 --room-height 5.0 --a-lat-max 2.5 --a-long-max 2.5 > models/track25/stdout.txt 2>&1
echo done
