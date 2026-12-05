#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: bash train/ops/antioch/run.sh SESSION_ID" >&2
    exit 2
fi

cd "$(dirname "$0")/../../.."
session=$1
out="runs/antioch/$session"
mkdir -p "$out"

release() {
    local status=$?
    trap - EXIT
    if ! uv run --no-sync antioch session release "$session" --force --json > "$out/release.json"; then
        exit 1
    fi
    while uv run --no-sync antioch session status "$session" --json > "$out/status-after.json" &&
        rg -q '^  "state": "stopping"' "$out/status-after.json"; do
        sleep 2
    done
    if ! uv run --no-sync antioch session list --json > "$out/sessions-after.json" ||
        rg --fixed-strings --quiet "\"$session\"" "$out/sessions-after.json"; then
        echo "Session release could not be verified for $session." >&2
        status=1
    fi
    exit "$status"
}
trap release EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

remote=train/ops/antioch/remote.sh
run_remote() {
    local log=$1
    shift
    if [[ -n ${AIRLEAGUE_SITE_BANK:-} ]]; then
        set -- env "AIRLEAGUE_SITE_BANK=$AIRLEAGUE_SITE_BANK" "$@"
    fi
    ANTIOCH_TRACE=1 uv run --no-sync antioch service exec --session "$session" --service sim \
        --no-stream --no-tty -- "$@" 2>&1 | tee "$out/$log"
}

uv run --no-sync antioch session status "$session" --json > "$out/status-before.json"
if ! run_remote prepare.log bash "$remote" prepare; then
    # Antioch keeps files installed before an interrupted source sync.
    rg -qi 'broken pipe|connection reset' "$out/prepare.log" || exit 1
    run_remote prepare-retry.log bash "$remote" prepare
fi
log=benchmark.log
status=0
run_remote "$log" bash "$remote" benchmark || status=$?
if [[ ${AIRLEAGUE_BENCH_TORCH:-0} == 1 ]] ||
    rg -qi 'Triton lookup failed|triton[./](compiler|runtime|backends)' "$out/$log"; then
    log=benchmark-torch.log
    status=0
    run_remote "$log" env AERODECK_NO_TRITON=1 bash "$remote" benchmark || status=$?
fi
if (( status != 0 )) && ! rg -qi 'CUDA out of memory' "$out/$log"; then
    exit "$status"
fi

if ! rg -q '^terrain=blue_mountains .*bank_designs=([2-9]|[1-9][0-9]+)$' "$out/$log"; then
    echo "Expected Blue Mountains terrain and a multi-design site bank. See $out/$log." >&2
    exit 1
fi
for n in 16384 65536 262144; do
    if ! rg -q "^N= *$n " "$out/$log"; then
        echo "Missing the N=$n result in $out/$log." >&2
        exit 1
    fi
done
