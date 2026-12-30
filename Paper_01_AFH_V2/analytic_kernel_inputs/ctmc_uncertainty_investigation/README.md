# CTMC-parameter uncertainty: finite scenario grid and continuous box

Private analytical checkpoint; no remote files modified. The model is
external-interference DATA only, with the original paper's nominal PHY
inputs, exact occupation-time failure-transition kernels, stationary initial
state, and pinned CSA #2 planned hop sequence. No joint DATA/ACK kernel,
duplicate objective, observation model, controller, map update cost, or
adaptive map-selection claim is evaluated.

## Source inputs and runnable workflow

Pinned source repository:
https://github.com/majid-moradikia/Wireless_Research/tree/03428ec9750bfe805c88d6cbbe6786ff06918fc7/Paper_01_AFH

The script reads local copies of the original archived channel table
(`../20_channel_link_external_only.csv`) and 560-bit Jeffreys DATA PER
fixture (`../paper01_gfsk_per.csv`). It reuses the analytic occupation
density from
`../../clarity_review_markov_kernel/verify_occupancy_kernel.py`
and the independently parity-verified pinned CSA #2 core from
`../correlation_investigation/investigate_correlation.py`.
No tracked source files are duplicated. The nominal exact matrix parity
against the prior independently validated F table is within 1.22e-15.

Python 3, NumPy, and SciPy; from workspace root run:

```bash
PYTHONDONTWRITEBYTECODE=1 python analytic_kernel_inputs/ctmc_uncertainty_investigation/investigate_ctmc_uncertainty.py
PYTHONDONTWRITEBYTECODE=1 python analytic_kernel_inputs/ctmc_uncertainty_investigation/investigate_continuous_box.py
```

The first script's optional `--skip-all37-scan` flag skips only the
all-phase full-map diagnostic. The first experiment writes
`matrix_grid.csv`, `targeted_map_scores.csv`,
`targeted_map_selections.csv`, `all37_full_phase_scan.csv`,
and `results.txt`. The second writes
`continuous_box_brackets.csv`, `continuous_box_cells.csv`,
`continuous_box_selections.csv`, and `continuous_results.txt`.
All risk columns labeled ppm are probability times 1e6, i.e. **expected
deadline misses per million offered payloads**.

## Finite scenario investigation

Settings: p in {0.05,0.1,0.15}; tau in {1,2,4} ms (core 9 scenarios).
An extended 12-scenario grid adds tau=8 ms. PHY, DATA duration 0.56 ms,
subevent spacing 1 ms, four planned subevents, test access address
0x8e89bed6, horizon length 50, and risk threshold 100 ppm (=1e-4)
are unchanged. For each p the initial distribution is stationary [1-p,p].
The nominal parameter pair is p=0.1, tau=2 ms. Every candidate map is
either all 37 channels (excluded_channel=-1) or one of the 37 maps with
one exclusion (excluded_channel=zero-based channel index). The three
targeted activation counters are 1000 (baseline from the pinned pilot),
15567 (previously identified closest full-map start to the nominal 100
ppm threshold), and 57344 (previously examined full-map failure start).

The nominal diagnostic chooses the largest feasible cardinality,
then minimum nominal DATA risk. The finite robust diagnostic uses the
same ordering with maximum risk over listed parameter pairs. These are
only reliability-risk selections over 38 maps under this model; they
are not the original B4 policy (which also considers duplicate cost).

Among all 65,536 circular 50-event full-map starts, 56,209 pass at
nominal parameters; 53,204 pass all nine core scenarios and 52,253
pass the extended twelve. There are respectively 3,005 and 3,956
nominal-feasible starts that violate at least one listed scenario.
These counts establish **finite-scenario** feasibility only, not
continuum feasibility; the sampled worst risk need not be the true box
supremum. At start 15567, the worst full-map grid risk occurs at high
p and *smallest* tau, unlike start 57344; risk need not be monotone in
tau because both within-packet occupation and cross-subevent dependence
change.

## Continuous-parameter box certification

Box: p in [0.05,0.15] and tau in [1,4] ms. Let rates
lambda=p/tau and mu=(1-p)/tau in reciprocal ms. For any tau subinterval
[a,b], every chain in the p/tau cell has

  lambda <= lambda_plus = p_high/a,
  mu >= mu_plus = (1-p_high)/b.

The dominating CTMC has up rate lambda_plus, down rate mu_plus, and
effective parameters p_plus=lambda_plus/(lambda_plus+mu_plus),
tau_plus=1/(lambda_plus+mu_plus). This effective parameter pair can be
outside the original box. Its stationary ON probability is at least
p_high, so stationary initial states can be coupled using one common
uniform.

Pathwise proof: use common up events of rate lambda, plus extra up
events of rate lambda_plus-lambda in the dominating process; use
common down events of rate mu_plus, plus extra down events of rate
mu-mu_plus in the original process. Up events map OFF to ON; down
events map ON to OFF. Starting with X_original<=X_plus, these events
preserve order and both process marginals are correct. Every DATA-window
ON occupation of X_original is therefore at most the corresponding
occupation of X_plus; the fixed-channel DATA PER is nondecreasing in
occupation, and the nonnegative product of conditional packet-failure
probabilities is nondecreasing in all occupations. The ordered-sequence
(and hence horizon) risk for every parameter in the interval is bounded
above by that evaluated at the dominating rates. The same coupling
shows risk is nondecreasing in p at fixed tau; the true box supremum
can occur at p_high with still-unknown tau.

Evaluate the upper process for every cell of a partition and take the
largest score. Splitting a cell yields dominating chains no greater
than that of the parent cell, so nested refinements can only tighten (or
leave unchanged) the upper envelope; the sampled in-box risk maximum
provides a **lower** bound. Refined lower points additionally include
p_high with partition endpoints. The calculations compare one, four,
and sixteen equal-width tau cells; no numerical search over all
continuum p/tau values is represented as exact. Integration uses strict
SciPy quadrature tolerances; the term "exact kernel" denotes analytical
marginalization of occupancy, evaluated numerically, not interval-certified
floating-point arithmetic.

Full continuous-box feasibility is certified for a map when its
computed upper envelope is at most 100 ppm; infeasibility is established
if any in-box evaluation exceeds 100 ppm. Anything else remains unresolved.
The chosen feasible map maximizes certified cardinality, then minimizes
its upper risk envelope among certified candidates. Maximum cardinality
is certified if the full map passes or the full map is proven infeasible
and a 36-channel candidate passes. A same-cardinality continuous minimax
winner is only certified when its upper envelope is below every same-K
competitor's lower bound.

### Representative box bounds (ppm)

| Start | Exclusion | In-box grid lower | 1-cell upper | 4-cell upper | 16-cell upper |
|---:|---:|---:|---:|---:|---:|
| 15567 | none | 167.297093 | 381.878993 | 237.764854 | 186.484307 |
| 15567 | 14 | 0.826199024 | 2.42278592 | 1.05890256 | 0.861454656 |
| 57344 | none | 280.130172 | 820.984116 | 343.542944 | 292.079620 |
| 57344 | 1 | 0.0434821372 | 0.124729087 | 0.061014813 | 0.045315139 |
| 1000 | none | 0.192214606 | 0.554913424 | 0.246314864 | 0.200269709 |

At 15567 the nominal all37 risk is 99.94504948 ppm (nominal
feasible), but the box cannot satisfy the constraint with all37.
Excluding channel 14 certifies feasibility and maximum cardinality K=36,
and its one-cell upper is smaller than every other same-K candidate's
lower risk, certifying minimax DATA risk among the tested K36 maps.
At 57344 the full map is infeasible even nominally (133.6445621 ppm);
excluding channel 1 gives continuous feasibility and proven maximal K=36,
but minimax ordering among all K36 candidates is not certified by 16 cells.
At 1000 all37 remains continuously feasible.

A 9- or 12-point finite scenario grid alone cannot provide this box
guarantee. These certifications apply only to the specified synthetic
CTMC p/tau box with fixed PHY and monotone DATA response. No confidence
level on the correctness of the box itself, model/PHY calibration,
parameters outside the box, measurement uncertainty, Wi-Fi non-CTMC
traffic, ACK/confirmation reliability, or full controller is implied.
