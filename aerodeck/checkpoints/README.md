# aerodeck checkpoints (in git, so every dev machine and GPU host has the same surrogate)

`deploy-all.pt`: the all-layout deployment ensemble (5 members) that the RL trust region
(`aerodeck/validate/reports/production_v2/trust_region.json`) was calibrated against. Trained on aether from
`bulk1`; original at `aether:~/cfsim-aerodeck/data/bulk1/deploy-all.pt`.

It is 122 MB, above GitHub's 100 MB per-file limit, so it is stored as byte-exact chunks. Rebuild it with:

```bash
cat aerodeck/checkpoints/deploy-all.pt.part-* > aerodeck/checkpoints/deploy-all.pt
```

```bash
shasum -a 256 aerodeck/checkpoints/deploy-all.pt
```

Expected sha256 (also the `Checkpoint SHA-256` in `trust_region.md`):
`6326915e64834dbc96d28ff0213aa6d5714931558ccec8dc881350492dd39736`

The rebuilt `deploy-all.pt` is git-ignored; only the parts are tracked.
