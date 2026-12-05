#!/usr/bin/env bash
# Pull both league metric logs and render the dashboard. Use --once for one refresh.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --once ) ]]; then
  printf 'Usage: %s [--once]\n' "$0" >&2
  exit 2
fi

interval=60
cache=runs/dash
mkdir -p "$cache" || exit 1

refresh() (
  staging=$(mktemp -d "$cache/.refresh.XXXXXXXX") || exit 1
  trap 'rm -f -- "$staging/aether.jsonl" "$staging/antioch.jsonl"; rmdir -- "$staging"' EXIT
  rsync -t --timeout="$interval" -e "ssh -o BatchMode=yes -o ConnectTimeout=$interval" \
    aether:airleague-league/runs/league-kl/metrics.jsonl "$staging/aether.jsonl" &
  aether_pid=$!
  uv run --no-sync antioch service cp --session ses-1X1K2GCFS5Q8PBF0T5PEK76JTZ \
    sim:/workspace/project/runs/league-c/metrics.jsonl "$staging/antioch.jsonl" &
  antioch_pid=$!

  status=0
  stale=()
  for name in aether antioch; do
    pid=$aether_pid
    [[ $name == antioch ]] && pid=$antioch_pid
    if ! wait "$pid" || [[ ! -s $staging/$name.jsonl ]] || ! mv -f -- "$staging/$name.jsonl" "$cache/$name.jsonl"; then
      printf '%s metrics copy failed or returned no data. Keeping any previous snapshot.\n' "$name" >&2
      stale+=(--stale "$name")
      status=1
    fi
  done

  python3 sim/tools/train_dashboard.py \
    --run "aether=$cache/aether.jsonl" "antioch=$cache/antioch.jsonl" \
    ${stale[@]+"${stale[@]}"} || exit 1
  exit "$status"
)

if [[ ${1:-} == --once ]]; then
  refresh
  exit $?
fi

trap 'exit 0' INT TERM
while :; do
  started=$SECONDS
  refresh || printf 'Dashboard refresh finished with an error.\n' >&2
  remaining=$((interval - (SECONDS - started)))
  if (( remaining > 0 )); then
    sleep "$remaining" &
    wait "$!"
  fi
done
