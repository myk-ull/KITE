#!/usr/bin/env bash
# Phase A uses the session workflow in train/ops/antioch/run.sh and its preflight.
set -euo pipefail

cd "$(dirname "$0")/../.."
out="${1:-runs/pilot/phaseA-r2}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
remote_root=/workspace/project
remote_out="$remote_root/runs/pilot"
source_archive="$remote_root/airleague-pilot-source.tar.gz"
output_archive="$remote_root/airleague-pilot-output.tar.gz"
session=

antioch() { uv run --no-sync antioch "$@"; }
release() {
    local status=$?
    trap - EXIT
    # Session creation can finish just before a local signal arrives.
    if [[ -z "$session" && -s "$out/session.json" ]]; then
        session=$(uv run --no-sync python -c 'import json,sys; print(json.load(sys.stdin)["session_id"])' \
            < "$out/session.json") || true
    fi
    if [[ -n "$session" ]]; then
        if antioch session release "$session" --force --json > "$out/release.json"; then
            while antioch session status "$session" --json > "$out/status-after.json" &&
                rg -q '"state": "stopping"' "$out/status-after.json"; do sleep 2; done
            if ! antioch session list --json > "$out/sessions-after.json" ||
                rg -q --fixed-strings "\"$session\"" "$out/sessions-after.json"; then
                echo "Release of $session could not be verified" >&2
                status=1
            fi
        else
            status=1
        fi
    fi
    exit "$status"
}
trap release EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

remote() { antioch service exec --session "$session" --service sim --no-stream --no-tty -- "$@"; }
copy_to() { antioch service cp --session "$session" "$1" "sim:$2"; }
copy_from() { antioch service cp --session "$session" "sim:$1" "$2"; }

sea_bank=fixedwing/bank/bank_v0_sealevel_truth.pt
if [[ ! -s "$sea_bank" ]]; then
    echo "Missing confirmed sea-level bank: $sea_bank" >&2
    exit 1
fi

antioch session new --verbose --json > "$out/session.json" 2> "$out/session.log"
session=$(uv run --no-sync python -c 'import json,sys; print(json.load(sys.stdin)["session_id"])' < "$out/session.json")
antioch session status "$session" --json > "$out/status-before.json"
remote env AIRLEAGUE_SITE_BANK=fixedwing/bank/bank_v0_truth.pt \
    bash train/ops/antioch/remote.sh prepare 2>&1 | tee "$out/prepare.log"

# Upload the trainer explicitly because train/ is outside the shared sync manifest.
COPYFILE_DISABLE=1 tar -czf "$out/source.tar.gz" --exclude '__pycache__' train/ppo.py train/pilot sim/rewards.py
copy_to "$out/source.tar.gz" "$source_archive"
remote tar xzf "$source_archive" -C "$remote_root"

# The Phase A budget includes its baseline and periodic evaluations.
training_status=0
remote python -u -m train.pilot --device cuda --seconds "${AIRLEAGUE_PILOT_SECONDS:-1500}" \
    --out "$remote_out/final" 2>&1 | tee "$out/final.log" || training_status=$?
remote tar czf "$output_archive" -C "$remote_out/final" .
copy_from "$output_archive" "$out/final.tar.gz"
tar xzf "$out/final.tar.gz" -C "$out"
if (( training_status == 0 )); then
    uv run --no-sync python -m train.pilot.dashboard "$out" --publish
fi
exit "$training_status"
