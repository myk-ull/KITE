# Aero-deck geometry gallery

[Contact sheet](gallery.png)

`/Users/michaelshen/Desktop/cfsim/.venv/bin/python -m aerodeck.validate.gallery`

Gallery source SHA-256 `6c128e89bdd756c2b784db24f0e4d8845c77639f30a5d939e8faafafead49aba`.

Ranked 3,874 accessible paired profiles from `bulk1-test-random-paired.parquet` and 145,824 accessible surrogate profiles from `bulk1-plus-100k-fresh-surrogate.parquet` in 103.3 s including reconstruction and rendering.

Raw vectors come from the O7 shards in `/Users/michaelshen/aerodeck-runs/snap1/data/bulk1` and the fresh Sobol sequence recorded in the surrogate Parquet metadata. Every reconstructed vector was checked against its profile hash.

Layout leaders maximize L/D among Tier 1 passes. Truth takes priority when the accessible paired sample contains a passing design. Extremes use the wider surrogate table, including designs that failed Tier 1. The high-dihedral example requires the tail tips to extend at least one fuselage diameter from the centerline. The tandem example minimizes the difference between secondary and primary wing areas relative to primary area.

CG and neutral-point markers use a fresh AeroBuildup calculation at 16 m/s with the analytic mass model. Static margin in a profile caption comes from that profile. Anchor powertrains and masses are grammar reconstructions. Each figure uses its own scale.

| Aircraft | Layout | Selection | Profile | Max L/D | Span (m) | Raw provenance | Hash |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| [Conventional](conventional.png) | Conventional | Top truth Tier 1 pass by maximum L/D | Truth | 23.7 | 3.173 | O7 index 20448 | `0ef5a970cde15cb7` |
| [V-tail](v-tail.png) | V-tail | Top truth Tier 1 pass by maximum L/D | Truth | 21.8 | 3.574 | O7 index 29659 | `121786e393b75235` |
| [Tailless](tailless.png) | Tailless | Top surrogate Tier 1 pass by maximum L/D | Surrogate | 29.3 | 4.479 | Fresh index 21103 | `3dd611d3d88baa6b` |
| [Tandem](tandem.png) | Tandem | Top surrogate Tier 1 pass by maximum L/D | Surrogate | 23.5 | 3.481 | Fresh index 663 | `872ba96ed2c3e225` |
| [Canard](canard.png) | Canard | Top surrogate Tier 1 pass by maximum L/D | Surrogate | 20.9 | 5.710 | Fresh index 26372 | `e7ba1a3cbbe8e11f` |
| [Twin-fin](twin-fin.png) | Twin-fin | Top truth Tier 1 pass by maximum L/D | Truth | 19.9 | 2.062 | O7 index 3482 | `28f73d3ba71d9153` |
| [Largest span](largest-span.png) | V-tail | 6.0000 m main-wing span | Surrogate | 18.1 | 6.000 | Fresh index 92483 | `1423f1b0dfe36fa9` |
| [Most swept flying wing](swept-wing.png) | Tailless | 50.00° leading-edge sweep | Surrogate | 25.4 | 4.313 | Fresh index 63247 | `61dbfa4c88497ca2` |
| [Highest endurance](endurance.png) | Tailless | 21.26 h surrogate endurance estimate | Surrogate | 34.7 | 5.228 | Fresh index 1187 | `160aa490c23afc40` |
| [High-dihedral V-tail](high-dihedral.png) | V-tail | 72.00° second-surface dihedral | Surrogate | 13.6 | 1.173 | Fresh index 79838 | `11ef0b0366ce8029` |
| [Equal-area tandem](equal-wing-tandem.png) | Tandem | 1.0000 second-to-main wing area ratio | Surrogate | 15.1 | 5.500 | Fresh index 46676 | `05ba1f4babcec061` |
| [Aerosonde](aerosonde.png) | Conventional | Published aircraft rebuilt with the grammar | — | — | 2.896 | Grammar anchor | `25006916b2821712` |
| [Skywalker X8](skywalker-x8.png) | Tailless | Published aircraft rebuilt with the grammar | — | — | 2.100 | Grammar anchor | `dcb8c194d6eec7d9` |
| [Zagi](zagi.png) | Tailless | Published aircraft rebuilt with the grammar | — | — | 1.422 | Grammar anchor | `72c95192f47e18b7` |
