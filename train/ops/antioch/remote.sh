#!/usr/bin/env bash
set -euo pipefail

cd /workspace/project
bank=${AIRLEAGUE_SITE_BANK:-fixedwing/bank/bank_v0.pt}
terrain=sim/terrain/blue_mountains.pt
checkpoint=aerodeck/checkpoints/deploy-all.pt
trust=aerodeck/validate/reports/production_v2/trust_region.json

case "${1:-}" in
    prepare)
        nvidia-smi
        python -u - <<'PY'
import sys

import numpy
import pyarrow
import torch
import triton

print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, CUDA {torch.version.cuda}")
print(f"Triton {triton.__version__}, NumPy {numpy.__version__}, PyArrow {pyarrow.__version__}")
device = torch.cuda.get_device_properties(0)
architectures = torch.cuda.get_arch_list()
print(f"{device.name}, capability {device.major}.{device.minor}, VRAM {device.total_memory / 2**20:.0f} MiB")
print(f"PyTorch architectures: {' '.join(architectures)}")
if (device.major, device.minor) != (12, 0) or "sm_120" not in architectures:
    raise SystemExit("Expected a Blackwell GPU and a PyTorch build with sm_120 kernels")
if tuple(map(int, torch.version.cuda.split("."))) < (12, 8):
    raise SystemExit("Expected CUDA 12.8 or newer")
torch.ones((), device="cuda").item()
PY
        for file in "$bank" "$terrain" "$trust"; do
            if [[ ! -s "$file" ]]; then
                echo "Missing required input $file" >&2
                exit 1
            fi
        done
        cat "$checkpoint".part-* > "$checkpoint"
        # Deployment digest from aerodeck/checkpoints/README.md and the trust region.
        printf '%s  %s\n' 6326915e64834dbc96d28ff0213aa6d5714931558ccec8dc881350492dd39736 "$checkpoint" |
            sha256sum --check
        sha256sum "$bank" "$terrain" "$trust"
        ;;
    benchmark)
        shift
        if (( $# == 0 )); then
            # Continue at the requested 65,536-env increment above 262,144.
            # At 786,432 the three float32 aero tables alone need 105.4 GiB
            # (aerodeck/schema.py and DeckSlots), beyond the requested GPU.
            set -- 16384 65536 262144 327680 393216 458752 524288 589824 655360 720896 786432
        fi
        echo "Site bank: $bank. AERODECK_NO_TRITON=${AERODECK_NO_TRITON:-0}. N: $*"
        sha256sum "$bank" "$terrain" "$trust" sim/bench.py fixedwing/pool.py \
            aerodeck/analytic/mass.py aerodeck/grammar/geometry.py \
            aerodeck/runtime/{builder,deck,interpolate,interpolate_cuda,labels,spectrum,trust}.py
        python -u - "$bank" <<'PY'
import sys

import torch

bank = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
print(f"Bank source density {bank['rho']:g} kg/m³, rows before re-gating {len(bank['raw']):,}")
PY
        set -- --n "$@"
        if [[ $bank == fixedwing/bank/bank_v0.pt ]]; then
            # This runbook benchmarks the surrogate site bank under the §8.5 experiment opt-in.
            config_file=$(mktemp)
            trap 'rm -f "$config_file"' EXIT
            printf '%s\n' '{"pool": {"allow_surrogate_decks": true}}' > "$config_file"
            set -- --config "$config_file" "$@"
        fi
        python -u -m sim.bench --device cuda --bank "$bank" --checkpoint "$checkpoint" \
            --trust-region "$trust" "$@"
        ;;
    *)
        echo "Usage: bash $0 prepare | benchmark [N ...]" >&2
        exit 2
        ;;
esac
