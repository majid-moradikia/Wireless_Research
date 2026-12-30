# Inter-event missed-delivery bursts (external DATA model)

Private offline diagnostic using the original paper's fixed-map DATA
model. No controller rerun, map update, manuscript edit, hardware claim,
or remote repository change.

## Reproducibility and inputs

Pinned original source:
https://github.com/majid-moradikia/Wireless_Research/tree/03428ec9750bfe805c88d6cbbe6786ff06918fc7/Paper_01_AFH

The script loads the existing 37 exact nominal-PHY deterministic DATA
failure matrices per tau from `../analytic_actual_per_validation.csv`
(see `../README_validation.md` for archived link powers, original
560-bit PER curve, integration and validation). It uses the already
parity-checked pinned CSA #2 valid-input core in
`../correlation_investigation/investigate_correlation.py`. The fixed
parameters are p=0.1, tau=0.25,2,8 ms; 0.56-ms DATA in each 1-ms
subevent; four subevents per 10-ms CIS event; test access address
0x8e89bed6; continuous stationary external X. Independent payloads are
offered one per CIS event and the same RF process continues across
events. These are DATA delivery misses, not ACK-confirmation misses.

Run with Python 3 and NumPy:

```bash
PYTHONDONTWRITEBYTECODE=1 python analytic_kernel_inputs/inter_event_burst_investigation/investigate_inter_event_bursts.py
```

Outputs: `phase_scan_summary.csv`, `horizon_burst_summary.csv`,
`adjacent_pairs_H50.csv`, `miss_count_pmf.csv`, `results.txt`.
H=50 is the original 0.5-s horizon; H=500 is a new fixed-map 5-s
diagnostic, not a controller assessment. Start counters 1000, 15567,
and 57344 and the previous illustrative K36 exclusions are tested. A
new exhaustive all37 scan of all 65,536 counter phases (with circular
wrap) picks the largest adjacent-pair probability difference at nominal
tau=2 (counter 50419) and largest triple difference (counter 44966).
These are illustrative data-dependent burst phases, not typical
horizons or optimized burst-aware policies. At 50419 also evaluate
fixed exclusions 1 and 14 from the prior experiments.

All fields with suffix ppm are **probability ×1,000,000**. For example,
adjacent-pair ppm means expected pairs of jointly missed consecutive
events per million adjacent event pairs, not misses per million payloads.
Fields beginning P or iid_P are probabilities; E[count] is expected
misses across the entire H-event horizon.

## Inter-event kernel and recurrence

Let F_k be the failure transition matrix across one complete subevent
(from its start to the next boundary). With four planned hops h_n and
T_ISO=10 ms, there is an additional 6-ms RF-only interval after the
four accounted 1-ms subevents. (The final DATA window's remaining
0.44 ms is already inside F.) Define

  K_n = F_(h_n1) F_(h_n2) F_(h_n3) F_(h_n4),

  L_n = K_n P_X(6 ms),      Q_n = P_X(10 ms) - L_n.

L is the event delivery-miss kernel and Q its delivery-success complement.
Both propagate to the next CIS event's RF boundary, including idle time.
Even if the payload is delivered early, the external RF process continues;
therefore the complement correctly marginalizes other DATA outcomes. Use
stationary initial pi and terminal vector of ones. The marginal miss is
q_n=pi L_n 1, adjacent pair pi L_n L_(n+1) 1, adjacent triple
pi L_n L_(n+1) L_(n+2) 1. Any pair i<j has probability

  pi L_i [P_X(10 ms)]^(j-i-1) L_j 1.

The time-inhomogeneous event-independent comparator uses the **same
per-event marginals q_n**, not their overall average. Thus this comparison
isolates across-event temporal dependence rather than deterministic
variability across CSA phases.

Two-state identity gives the precise adjacent covariance mechanism:
J=1 pi, P_X(t)=J+exp(-t/tau)(I-J). The pair difference from q_i q_(i+1)
is pi L_i (I-J) L_(i+1) 1; equivalently it is

  exp(-6/tau) pi K_i (I-J) K_(i+1) 1.

A nonadjacent pair additionally contributes exp(-(j-i-1)*10/tau).
This identity is a mathematical explanation of why the extra inter-event
guard suppresses dependence at small tau, without replacing the
actual calibrated channel-dependent products.

### Probability generating function and run automaton

The miss-count PGF is the ordered product

  pi product_(n=1)^H [ Q_n + z L_n ] 1.

Its coefficient row recursion gives the count distribution without
enumerating all 2^H event patterns. A separate factorial-moment recursion
propagates RF-state rows p,m1,m2:

  p' = p T,
  m1' = m1 T + p L,
  m2' = m2 T + 2 m1 L,

where T=P_X(10 ms) and m2 stores E[N(N-1)] by RF state. Thus
variance = (m2+m1)1 - (m1 1)^2. The script validates against
coefficient moments and the explicit all-pairs covariance formula
for H=50. The mean is identical to the phase-IID mean, sum q_n.

For run length r, use states 0,...,r-1 for the current uninterrupted
miss count and an absorbing flag for having reached length r; all
states retain RF boundary mass. Success Q resets to zero, miss L
increments or absorbs, and absorbed mass continues with T. The final
absorbed mass yields P(at least one run of r or more missed events).
r=1 matches the nonzero-count probability. The run automaton, count
PMF, and adjacent pair calculation match independent exhaustive
binary-pattern enumeration for the first six real events of every
tested horizon. No independence within the Markov RF path is assumed.

## Representative results and interpretation

Over all all37 start phases, the actual vs phase-IID average adjacent
pair risk (ppm) is:

| tau (ms) | Actual pair | IID pair | Ratio | Actual/IID triple ratio |
|---:|---:|---:|---:|---:|
| 0.25 | 0.002061679 | 0.002061679 | 1.000 | 1.000 |
| 2 | 0.001351652 | 0.001258522 | 1.074 | 1.138 |
| 8 | 0.007545455 | 0.002169373 | 3.478 | 11.054 |

At selected counter 50419, tau=8 ms, the two adjacent marginal
miss risks are 0.0035931974 and 0.0147631856; joint miss probability
is 0.00021866613 vs phase-independent 0.00005304704. Hence
P(next misses | current misses)=0.06085558, compared with
unconditional next-miss probability 0.01476319. In H50 from this
phase, all37 P(run>=2)=0.0002186661 vs IID 0.00005304704,
count variance 0.01860730 vs IID 0.01827606; P(any miss) is
0.01828554 vs IID 0.01845114. Mean risk is 370.13884 ppm, so this
illustrative full-map horizon is not feasible for the 100-ppm target.

The same H50 with fixed exclusions 1 or 14 yields tau8 mean risks
2.95627 or 0.6570634 ppm and run>=2 probabilities 1.26935e-10
or 2.74477e-11, respectively. This does not guarantee longer
horizon performance: the same exclusion 1 over H500 from 50419
has mean 524.0292 ppm, illustrating sensitivity to actual ordered
hop schedule.

At selected counter 44966, tau8 H50 all37 mean event risk 53.75039
ppm meets a 100-ppm mean-risk target, yet P(run>=3)=6.635826e-11
versus IID 4.690196e-12 (~14.15×). Absolute burst probabilities
remain very small, and the ordinary original start examples often
have even smaller run probabilities. A relative increase alone
does not establish perceptible audio degradation or hardware harm.

These results use deterministic numerical evaluation of the analytical
DATA occupation kernel, fixed synthetic PHY, CTMC rates and planned
CSA #2 hops. They do not include measured interference, packet
confirmation/duplicate tails, varying traffic parameters, dynamic
map adaptation, ISO scheduling implementation, decoder or audio
perception effects.
