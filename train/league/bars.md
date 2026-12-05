# Gates for the league

**G1 is report-only (user decision S22, 2026-12-05):** train on the current start geometry; the quad stays the
slight underdog (teacher vs teacher 30–34% quad hits, 49–60% fixed-wing reaches). The text below is the original gate.

G1 follows plan-tasks §6. Both teachers must win 30–70% of all episodes on
each map under the chosen start distribution. A win means the simulator's
declared winner. Timeouts and crashes without a declared winner remain in
the denominator. Use independent confirmation seeds and report 95% Wilson
intervals. Require both intervals to lie inside the gate on each map.

G3 follows plan-train §1. On each map, replace one teacher at a time with
the corresponding deterministic imitation brain. Use the same episode
seeds and confirmed design distribution for both sides of the comparison.
Each brain must be within three absolute percentage points of its teacher
on both maps. Three points operationalizes the spec's “few %” for this
run. Report the rates, their counts and the paired difference.

Promote the initial BC pair and each league snapshot to the anchor panel.
Track progress as the arithmetic mean of the per-side win rates over
both maps and the fixed anchor set. Report per-matchup rates alongside the
mean so decreases against any anchor remain visible.
