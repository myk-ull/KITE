#!/bin/bash
# Builds refs/l2f/hover_eval/train_and_eval with the same flags CMake uses for learning-to-fly's training targets.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
L2F="$HERE/../learning-to-fly"
RLT="$L2F/external/rl_tools"
COMMIT=$(git -C "$RLT" rev-parse HEAD)
/usr/bin/c++ -DRL_TOOLS_BACKEND_ENABLE_ACCELERATE -DRL_TOOLS_COMMIT_HASH=$COMMIT -DRL_TOOLS_ENABLE_JSON \
  -I"$RLT/external/json/include" -I"$RLT/include" -I"$L2F/include" -I"$L2F/src" \
  -O3 -DNDEBUG -std=gnu++17 -arch arm64 -Ofast \
  -o "$HERE/train_and_eval" "$HERE/train_and_eval.cpp" -framework Accelerate
echo "built $HERE/train_and_eval"
