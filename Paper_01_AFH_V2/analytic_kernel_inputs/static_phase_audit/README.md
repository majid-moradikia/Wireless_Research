# Section VI-A nominal static all-phase audit: 512-bridge vs exact DATA F

Private, offline analytical comparison. No source repository, manuscript,
controller, ACK/duplicate objective, or held replay was changed or rerun.

## Inputs and run

Pinned original project:
https://github.com/majid-moradikia/Wireless_Research/tree/03428ec9750bfe805c88d6cbbe6786ff06918fc7/Paper_01_AFH

- Original nominal PHY, p=0.1, tau=2 ms, four planned subevents per
  CIS event; 50-event horizon; AA=0x8E89BED6. The 37 complete
  DATA F matrices come from existing validated inputs:
  `../analytic_actual_per_validation.csv` (exact occupation-integrated
  deterministic matrices) and
  `../bridge_calibration_investigation/kernel_cells.csv` (original
  seed-2001 N=512 bridge reproduction). See their README files for
  archived link powers, PER fixture and validation. "Exact" here means
  deterministic analytical marginalization evaluated numerically, not
  hardware truth.
- Bank and policy rules follow pinned
  `src/afh/optimization.py::select_static`, `marginal_index`,
  `circular_mean`, and `_cycle_metrics`. The full map is bank row 0,
  followed by exclusions 36 down to 0 (ascending enabled-tuple order).
  The vectorized valid-input CSA #2 implementation follows pinned
  `src/afh/channel_selection.py`; it was checked against exact scalar
  source-derived sequences on representative counters (including wrap)
  and all 50 events at start1000 for every map.
- Two archived source subsets were retrieved from the pinned
  `results/reference/tables/20B_coverage.csv` and
  `20B_screening.csv` (H=50, external_only, B0–B3):
  `archive_20B_H50_external_coverage.csv`,
  `archive_20B_H50_external_screening.csv`.
  The paired combined scenario has the same DATA risk because local Y
  affects only the phone ACK receiver in the model.

Python 3 and NumPy. From workspace root:

```bash
PYTHONDONTWRITEBYTECODE=1 python analytic_kernel_inputs/static_phase_audit/audit_static_phases.py
```

This regenerates 2,490,368 map/event schedules and scores 132,345
distinct ordered four-hop sequences; then computes every 65,536 circular
start at H50 for each of 38 maps. Nonnegative block-prefix/suffix rolling
sums, exact direct H50 full-map Markov sums, and stable direct re-sums near
thresholds or ranking ties match the pinned arithmetic policy.
A guard requests more stable arithmetic; it never relaxes the 1e-4
feasibility threshold or artificially merges distinct costs.

## Policy and evaluation semantics

For each fixed map and start, the Markov event risk is pi F_h1 F_h2 F_h3
F_h4 1. The independent event risk replaces each F by its own
stationary marginal DATA loss. Average over the planned 50-event
circular horizon. Each calibration uses its own marginals. Only DATA
risk is audited, not ACK or duplicate/total-attempt objectives.

- B0: all37 always, including failed horizons.
- B1: full map if its independent forecast passes, otherwise the one
  36-channel marginal DATA map if it passes the independent screen.
  Both calibrations omit channel 1 by the pinned (PER,channel-index)
  ranking. Natural scope is unavailable if neither passes.
- B2: full map if its independent forecast passes, otherwise choose
  the minimum independent-risk 36-channel map if feasible.
- B3: same maximum-cardinality-first selection under Markov risk.
  Within K36 minimize Markov risk; exact risk ties are resolved by
  ascending enabled tuple. In natural scope -1 is unavailable, never
  a fallback map or a negative Python index.
- Fixed36 diagnostic: retain B1's fixed omitted-channel map and B2/B3
  K36 minima regardless of feasibility, exactly as the archive does.

The common Markov evaluator for the first table uses each calibration's
own F, and coverage is count of passing choices divided by all 65,536
starts (including unavailable starts in the denominator). Mean risk is
over available choices; availability can differ by policy. Matched
policy comparisons separately use common available starts and report
same-K comparison. Overlapping circular starts are deterministic
enumerations, not independent random observations or packet trials.

## Findings

Archived 512-bridge counts match every B0–B3 natural/fixed archived
coverage field inspected and all seven bank screening fields, including
the exact selected-cardinality counts. Mean archived risk differences
are ≤4.41e-13 ppm (floating-point rounding). The source re-sum counts
for the two DATA risk criteria are 125+98=223, also reproduced.

| Natural policy | 512 bridge common passes | Exact common passes | 512 reference mean ppm | Exact reference mean ppm |
|---|---:|---:|---:|---:|
| B0 | 56,288 | 56,209 | 67.04601584 | 67.00822205 |
| B1 | 60,974 | 60,897 | 21.40440983 | 21.35262473 |
| B2 | 62,640 | 62,563 | 18.51243865 | 18.47138921 |
| B3 | 65,458 | 65,458 | 10.76917847 | 10.64166358 |

The original B3's 99.880981% coverage is exactly maintained after
deterministic re-selection, and its unavailable set of 78 starts
does not change. However, its selected full/reduced counts change
from 56,288/9,170 to 56,209/9,249. Of all natural B3 choices,
113 differ (80 full→reduced, one reduced→full, 32 different omitted
channels at K36). Evaluated under exact F, the original B3 choices
pass at 65,378 starts; reselecting exact restores 65,458. This
distinguishes a point-estimator feasibility decision from feasibility
under the population synthetic model. Of all full-map starts, 80
bridge-feasible starts fail exact and one bridge-infeasible start
passes exact. Among all 2,490,368 map/start combinations, 926
bridge Markov passes fail exact and 328 bridge fails pass exact.

Example counter 45448: original bridge full-map score 99.60827 ppm
passes, but exact score 100.73613 ppm fails. Exact B3 excludes channel
14, giving exact mean risk 3.39356 ppm. This is a boundary decision
change, not a general claim that risk values diverge dramatically.
For bridge-vs-exact B3 on jointly exact-feasible, same-cardinality
choices, maximum exact risk regret is only 0.06849234 ppm, and natural
mean regret over 65,377 comparable starts is 0.0000117942 ppm.

The independent-screen false-pass phenomenon persists: whole-bank
I-only passing/Markov failing counts are 100,357 bridge vs 100,492
exact; no Markov-pass/IID-fail combinations. Natural B2 false passes
are 2,896 vs 2,973; exact B2 versus B3 decisions differ at 3,700 starts
(3,632 with bridge F). At obligatorily K36 across all starts, B2/B3
exact mean common reference risks are 1.56756502/1.27673496 ppm,
versus archived bridge 1.57444722/1.27963883. Thus the exact same-K
B3 benefit is 0.29083006 ppm, not a consequence of dropping a
different number of channels. Natural comparisons can mix K37 and K36;
their matched common-availability and same-K subsets are reported
separately.

## Outputs

`policy_summary.csv`, `screening_summary.csv`, `archive_parity.csv`,
`choice_disagreements.csv`, `feasibility_transfer.csv`,
`same_K_risk_deltas.csv`, `matched_policy_objectives.csv`,
`decision_examples.csv`, `choices.npz`, and `results.txt`.

The NPZ contains natural and fixed choices for both models and the
bank-row-to-excluded-channel lookup. Row -1 is unavailable; use the
scope/policy arrays to interpret its first axis. Do not treat static
coverage or the exact-data audit as observed delivery outcomes,
hardware guarantee, dynamic controller performance, or evidence
about ACK/duplicate objective rankings. The independent vs Markov
comparisons concern only the nominal synthetic external DATA model
and the specified 38-map static bank.
