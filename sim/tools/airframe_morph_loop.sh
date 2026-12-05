#!/usr/bin/env bash
# Refresh the live airframe morphs. Pass --once for a single pull and render.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --once ) ]]; then
  printf 'Usage: %s [--once]\n' "$0" >&2
  exit 2
fi

interval=180
session=ses-1X1K2GCFS5Q8PBF0T5PEK76JTZ
cache=runs/morph-src
out=sim/replays/morph
antioch_runs=(league-af league-af-tandem league-af-twinfin)
mkdir -p "$cache" "$out" || exit 1

refresh() (
  staging=$(mktemp -d "$cache/.pull.XXXXXXXX") || exit 1
  trap 'rm -rf -- "$staging"' EXIT

  names=()
  pids=()
  for run in "${antioch_runs[@]}"; do
    name="antioch-$run"
    names+=("$name")
    uv run --no-sync antioch service cp --session "$session" \
      "sim:/workspace/project/runs/$run/airframe.jsonl" "$staging/$name.jsonl" &
    pids+=("$!")
  done
  name=aether-league-af
  names+=("$name")
  scp -q -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 \
    aether:airleague-league/runs/league-af/airframe.jsonl "$staging/$name.jsonl" &
  pids+=("$!")

  args=()
  status=0
  for i in "${!names[@]}"; do
    name=${names[$i]}
    snapshot="$cache/$name.jsonl"
    if ! wait "${pids[$i]}" || [[ ! -s $staging/$name.jsonl ]] || \
        ! mv -f -- "$staging/$name.jsonl" "$snapshot"; then
      printf 'Could not refresh %s. Keeping any previous copy.\n' "$name" >&2
      args+=(--stale "$snapshot")
      status=1
    fi
    args+=(--source "$snapshot")
  done
  uv run --no-sync python -m sim.tools.airframe_morph --refresh-index "$out/index.html" "${args[@]}" || exit 1
  exit "$status"
)

if [[ ${1:-} == --once ]]; then
  refresh
  exit $?
fi

trap 'exit 0' INT TERM
while :; do
  started=$SECONDS
  refresh || printf 'Airframe morph refresh exited %s.\n' "$?" >&2
  remaining=$((interval - (SECONDS - started)))
  if (( remaining > 0 )); then
    sleep "$remaining" &
    wait "$!"
  fi
done
