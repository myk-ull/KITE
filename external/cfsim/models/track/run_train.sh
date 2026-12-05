#!/bin/sh
# MLP #2 training (plan-track.md pre-registration): warm-started run, then the from-scratch control on the same round-0 data.
set -e
cd "$(dirname "$0")/../.."
.venv/bin/python -m train.track_train --init warm --dir models/track/warm > models/track/warm_stdout.txt 2>&1
.venv/bin/python -m train.track_train --init scratch --dir models/track/scratch --data0 models/track/warm/data/data_r0.npz > models/track/scratch_stdout.txt 2>&1
cp models/track/warm/student.npz models/track/student.npz
cp models/track/scratch/student.npz models/track/student_scratch.npz
echo done
