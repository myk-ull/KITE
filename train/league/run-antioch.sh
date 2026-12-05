#!/usr/bin/env bash
# Own the Antioch session and stream its checkpoint bundles to the eval host.
set -euo pipefail
cd "$(dirname "$0")/../.."

config=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
g1=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
mkdir -p "$3"
out=$(cd "$3" && pwd)
shift 3
remote_root=/workspace/project
remote_out=${AIRLEAGUE_REMOTE_OUT:-$remote_root/runs/league}
aether_root=${AIRLEAGUE_AETHER_ROOT:-airleague-job-r}
# OPEN: no source. Transport poll interval and fixed eval seed.
poll=${AIRLEAGUE_LEAGUE_POLL_S:-30}
eval_seed=${AIRLEAGUE_EVAL_SEED:-2}
eval_bank_limit=${AIRLEAGUE_EVAL_BANK_LIMIT:-256} # OPEN: no source. Startup registration budget.
session=
evaluator=
antioch() { uv run --no-sync antioch "$@"; }
remote() { antioch service exec --session "$session" --service sim --no-stream --no-tty -- "$@"; }
copy_to() { antioch service cp --session "$session" "$1" "sim:$2"; }
copy_from() { antioch service cp --session "$session" "sim:$1" "$2"; }

release() {
    [[ -n "$session" ]] || return 0
    # Capacity is scarce: AIRLEAGUE_KEEP_SESSION=1 leaves the session up for the next run (release it by hand).
    if [[ "${AIRLEAGUE_KEEP_SESSION:-0}" == "1" ]]; then
        echo "keeping session $session (AIRLEAGUE_KEEP_SESSION=1)" >&2
        session=
        return 0
    fi
    antioch session release "$session" --force --json > "$out/release.json" || return 1
    antioch session status "$session" --json > "$out/status-after.json" || return 1
    while rg -q '"state": "stopping"' "$out/status-after.json"; do
        sleep 2
        antioch session status "$session" --json > "$out/status-after.json" || return 1
    done
    rg -q '"state": "stopped"' "$out/status-after.json" || return 1
    session=
}

cleanup() {
    local result=$?
    trap - EXIT
    if [[ -z "$session" && ! -s "$out/release.json" && -s "$out/session.json" ]]; then
        session=$(jq -er .session_id "$out/session.json") || true
    fi
    release || result=1
    exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

pull_training() {
    local bundle="$out/.exchange.tar.gz"
    if copy_from "$remote_out/exchange.tar.gz" "$bundle" > "$out/exchange-copy.log" 2>&1; then
        tar xzf "$bundle" -C "$out"
    else
        return 1
    fi
}

sync_evals() {
    [[ "${AIRLEAGUE_NO_AETHER:-0}" == "1" ]] && return 0
    local evaluation="$aether_root/runs/league/"
    if [[ -s "$out/training_designs.json" ]]; then
        rsync -a --delay-updates \
            --include '/training_designs.json' --include '/run_config.json' --include '/metrics.jsonl' \
            --include '/bc/***' --include '/checkpoints/***' --exclude '*' "$out/" "aether:$evaluation" || return 1
        if [[ -z "$evaluator" ]]; then
            rsync -t "$config" "aether:${evaluation}geometry.json" || return 1
            ssh -o BatchMode=yes aether "cd '$aether_root' && ~/aerodeck-venv/bin/python -u -m train.evals.panel \
                --device cuda --out runs/league --config runs/league/geometry.json --seed '$eval_seed' \
                --bank-limit '$eval_bank_limit' --watch" \
                > "$out/aether.log" 2>&1 &
            evaluator=$!
        fi
        if [[ -s "$out/training_done.json" ]]; then
            rsync -t "$out/training_done.json" "aether:$evaluation" || return 1
        fi
    fi
    rsync -a --include '/evals.jsonl' --include '/replays/***' --include '/recorded/***' --exclude '*' \
        "aether:$evaluation" "$out/" || return 1
    uv run --no-sync python -m train.evals.dashboard "$out" || return 1
    cp "$out/dashboard.html" sim/replays/league_dashboard.html
    if [[ -s "$out/evals.jsonl" ]]; then
        local latest
        latest=$(tail -n 1 "$out/evals.jsonl" | jq -r '.replay // empty')
        if [[ -n "$latest" && -s "$out/$latest" ]]; then
            cp "$out/$latest" sim/replays/league_latest.html
        fi
    fi
}

uv run --no-sync python -c '
from pathlib import Path
import sys
from train.league.__main__ import validate_geometry
validate_geometry(Path(sys.argv[2]), Path(sys.argv[1]))
' "$config" "$g1"
no_aether=${AIRLEAGUE_NO_AETHER:-0}  # 1: train and sync to the Mac only (aether login down)
if [[ "$no_aether" != "1" ]]; then
ssh -o BatchMode=yes aether "mkdir -p '$aether_root/runs/league' && test ! -e '$aether_root/runs/league/training_done.json'"
# Ship every runtime package the run imports (the safety layer lives in fixedwing/ and contracts/).
rsync -aR --exclude '__pycache__' --exclude 'sim/replays' --exclude 'fixedwing/bank' \
    train policy sim fixedwing contracts quadcopter \
    external/cfsim/ui/static/vendor/three-0.170.0 "aether:$aether_root/"
fi

if [[ -n "${AIRLEAGUE_SESSION:-}" ]]; then
    # Reuse a live session (capacity is scarce); it is still released at the end.
    printf '{"session_id":"%s","reused":true}\n' "$AIRLEAGUE_SESSION" > "$out/session.json"
else
    antioch session new --idle-timeout 10m --verbose --json > "$out/session.json" 2> "$out/session.log"
fi
session=$(jq -er .session_id "$out/session.json")
remote env AIRLEAGUE_SITE_BANK=fixedwing/bank/bank_v0_truth.pt \
    bash train/ops/antioch/remote.sh prepare > "$out/prepare.log" 2>&1
COPYFILE_DISABLE=1 tar czf "$out/source.tar.gz" --exclude '__pycache__' --exclude 'sim/replays' \
    --exclude 'fixedwing/bank' train policy sim fixedwing contracts quadcopter
copy_to "$out/source.tar.gz" "$remote_root/league-source.tar.gz"
remote mkdir -p "$remote_out"
remote tar xzf "$remote_root/league-source.tar.gz" -C "$remote_root"
copy_to "$config" "$remote_out/geometry.json"
copy_to "$g1" "$remote_out/g1_confirmation.jsonl"

pilot=()
if [[ -n "${AIRLEAGUE_PILOT_CHECKPOINT:-}" ]]; then
    pilot_filename=$(basename "$AIRLEAGUE_PILOT_CHECKPOINT")
    remote mkdir -p "$remote_out/pilot/reports"
    copy_to "$AIRLEAGUE_PILOT_CHECKPOINT" "$remote_out/pilot/$pilot_filename"
    pilot=(--pilot-checkpoint "$remote_out/pilot/$pilot_filename")
    if [[ -n "${AIRLEAGUE_PILOT_REPORTS:-}" ]]; then
        for map in blue_mountains flat; do
            copy_to "$AIRLEAGUE_PILOT_REPORTS/$map.json" "$remote_out/pilot/reports/$map.json"
        done
        pilot+=(--pilot-reports "$remote_out/pilot/reports")
    fi
fi
remote python -u -m train.league --device cuda --out "$remote_out" --config "$remote_out/geometry.json" \
    --g1-report "$remote_out/g1_confirmation.jsonl" --exchange ${pilot[@]+"${pilot[@]}"} "$@" \
    > "$out/training.log" 2>&1 &
trainer=$!
while kill -0 "$trainer" 2>/dev/null; do
    if pull_training; then sync_evals || true; fi
    sleep "$poll"
done
status=0
wait "$trainer" || status=$?
pull_training || status=1
release
if [[ "$status" -ne 0 && -s "$out/training_designs.json" && ! -s "$out/training_done.json" ]]; then
    printf '{"interrupted":true}\n' > "$out/training_done.json"
fi
sync_evals
if [[ -n "$evaluator" ]]; then
    while kill -0 "$evaluator" 2>/dev/null; do
        sleep "$poll"
        sync_evals
    done
    wait "$evaluator"
    sync_evals
fi
exit "$status"
