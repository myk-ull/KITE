#!/usr/bin/env bash
# Sync the co-design ledger and its compact airframe inputs, then publish the gallery.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1

case "${1:-}" in
  ""|--once) ;;
  *) printf 'Usage: %s [--once]\n' "$0" >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then
  printf 'Usage: %s [--once]\n' "$0" >&2
  exit 2
fi

interval=120
refresh() {
  local sync_status=0
  mkdir -p runs/codesign-a || return
  # candidates.pt contains raw rows only. confirmed.pt packs the truth tables.
  rsync -rt --timeout="$interval" -e "ssh -o BatchMode=yes -o ConnectTimeout=$interval" \
    --include='/generations.jsonl' --include='/best.pt' --include='/state.pt' \
    --include='/truth/' --include='/truth/*/' \
    --include='/truth/*/confirmed.json' --include='/truth/*/candidates.pt' \
    --exclude='*' aether:airleague-league/runs/codesign-a/ runs/codesign-a/ || sync_status=$?
  if (( sync_status != 0 )); then
    printf 'Aether sync exited %s. Rendering the data available locally.\n' "$sync_status" >&2
  fi
  uv run --no-sync python -m sim.tools.codesign_gallery \
    --runs runs/codesign-a runs/codesign-mps-all runs/codesign-mps-tailless \
    --out sim/replays/codesign/index.html || return
  return "$sync_status"
}

if [[ ${1:-} == --once ]]; then
  refresh
  exit $?
fi
trap 'exit 0' INT TERM
while :; do
  started=$SECONDS
  refresh || printf 'Gallery refresh exited %s.\n' "$?" >&2
  remaining=$((interval - (SECONDS - started)))
  if (( remaining > 0 )); then
    sleep "$remaining" &
    wait "$!"
  fi
done
