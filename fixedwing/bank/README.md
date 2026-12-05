# Fixed-wing design bank

`bank_v0.pt` is gated at **1.1117 kg/m³**, the ISA density at the approximate 1,000 m Blue Mountains datum
(SIM decisions S2 and S16). `bank_v0_sealevel.pt` is gated at **1.225 kg/m³** for the flat fallback. Re-gate at
the actual site density if the terrain datum changes.

Both banks use the production all-layout ensemble and its calibrated trust region. The builder draws the
grammar seed bank once, then samples equal-sized batches from the local and global phases. Each round also
uses perturbations from the grammar's local sampler to draw around the most promising rows in each layout.
These variants must pass the grammar geometry check before they enter the gate. The builder assesses trust on
every proposal and builds every trusted one at the requested density with LQR and the tier-1 step test.
Accepted designs also pass numerical validity, battery fit, balance, and the SIM §5 RK4 gate
`max(abs(eigenvalues)) * 0.01 <= 2.785`. Every distinct passing design is kept.

## Build

Run from the repo root after `uv sync --extra aero --extra data --extra dev` and checkpoint assembly
([checkpoint README](../../aerodeck/checkpoints/README.md)).

```bash
uv run python -m fixedwing.bank.build --device cuda --rho 1.1117 --out fixedwing/bank/bank_v0.pt
uv run python -m fixedwing.bank.build --device cuda --rho 1.225 --out fixedwing/bank/bank_v0_sealevel.pt
uv run python -m fixedwing.bank.build --device cuda --rho 1.1117 --out fixedwing/bank/bank_v0.pt \
  --fill-layouts-from fixedwing/bank/bank_v0_sealevel.pt
```

On aether, use `PYTHONPATH="$PWD" ~/aerodeck-venv/bin/python` in place of `uv run python` and pass
`--checkpoint "$HOME/cfsim-aerodeck/data/bulk1/deploy-all.pt"` to each command. The default sampling budget is
600 seconds per density and is checked between rounds. The CLI requires at least 256 passing
designs by default. It prints the pass rates and layout counts before saving. The final command proposes
rows from any family missing in the site bank and adds the rows that pass the full gate at site density.

## Load

```python
bank = torch.load(path, map_location="cpu", weights_only=True)
raw = bank["raw"]  # Float32 CPU tensor, shape (N, len(RAW_FIELDS)).
rho = bank["rho"]  # kg/m³, use this when rebuilding decks for the bank's datum.
```

`design_hash` and `layout_family` are lists aligned with the raw rows. `gate_flags` holds a Boolean tensor
per gate in the same order. The file includes `raw_fields`, both input SHA-256 digests, the RK4 criterion,
sampling parameters and `summary`. The sim rebuilds the decks at startup. The trust rate and joint acceptance
rate use all proposals as the denominator. The other gate rates use the trusted proposals evaluated at that density.

## RTX 3090 results

Both runs shared aether's RTX 3090 and each sampled for **605.3 s**. The site bank then re-gated all 547
sea-level canards in **4.8 s** and accepted 490. Site counts and rates below include that pass. Local variants
contributed 32,210 site rows and 41,511 sea-level rows before the cross-density pass. The saved files are
16,594,166 bytes and 21,056,829 bytes, respectively.

| Layout | Blue Mountains | Sea level |
| --- | ---: | ---: |
| Conventional | 8,131 | 9,145 |
| Twin-fin | 1,152 | 4,151 |
| Tandem | 2,273 | 7,966 |
| V-tail | 12,383 | 11,209 |
| Canard | 490 | 547 |
| Tailless | 8,285 | 8,499 |
| **Total** | **32,714** | **41,517** |

| Gate | Blue Mountains | Sea level |
| --- | ---: | ---: |
| Trusted | 174,045 / 346,389 (50.25%) | 177,395 / 341,805 (51.90%) |
| Tier 1 | 37,420 / 174,045 (21.50%) | 51,947 / 177,395 (29.28%) |
| Step test | 37,420 / 174,045 (21.50%) | 51,947 / 177,395 (29.28%) |
| LQR | 173,327 / 174,045 (99.59%) | 176,691 / 177,395 (99.60%) |
| Numerical validity | 173,781 / 174,045 (99.85%) | 177,131 / 177,395 (99.85%) |
| Battery fit | 156,804 / 174,045 (90.09%) | 162,296 / 177,395 (91.49%) |
| Balance | 85,364 / 174,045 (49.05%) | 87,206 / 177,395 (49.16%) |
| RK4 margin | 174,045 / 174,045 (100.00%) | 177,395 / 177,395 (100.00%) |
| All gates | 32,714 / 346,389 (9.44%) | 41,517 / 341,805 (12.15%) |
