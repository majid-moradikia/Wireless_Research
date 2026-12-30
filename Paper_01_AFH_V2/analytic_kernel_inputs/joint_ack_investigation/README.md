# Joint DATA/ACK sampled-kernel decomposition and duplicate tails

Private offline validation; no original source, manuscript, controller, or
remote repository was changed.

## Reproducibility and caveat

Pinned project:
https://github.com/majid-moradikia/Wireless_Research/tree/03428ec9750bfe805c88d6cbbe6786ff06918fc7/Paper_01_AFH

- Original `configs/pilot.json`: external X and collocated Y independent
  stationary two-state CTMCs, both p=0.1, tau=2000 us, 1000-us subevent,
  560-us DATA window, 710–790-us ACK window, four planned subevents;
  external bridge seed 2001, collocated seed 2002, 512 accepted paths per
  source endpoint group. Original `src/afh/interference.py::bridges`
  rejection generation is reused through the validated local script
  `../bridge_calibration_investigation/investigate_bridge_calibration.py`.
- `../20_channel_link.csv` supplies the original archived combined
  scenario's exact nominal link powers. `../paper01_gfsk_per.csv` supplies
  the 560-bit DATA Jeffreys curve; `../paper01_gfsk_ack_per.csv` supplies
  the 80-bit ACK monotone Jeffreys curve. Interpolation follows pinned
  `src/afh/phy.py`: linear interpolation in log odds versus SINR dB,
  constant endpoint probabilities, ACK desired-power attenuation
  (1-ya)+ya*10^(-3/10), linear interference addition. The archived DATA
  and ACK marginal probabilities reproduce within 2.45e-15.
- Reuse the exact-command-parity-tested CSA #2 core from
  `../correlation_investigation/investigate_correlation.py`, original AA
  0x8e89bed6, 50-event horizon. Test starts 1000 and 57344 and all37,
  K36 exclude 1, 2, or 36 (zero-based indices). At start 1000, all eight
  archived fixed-map Markov DATA-miss/duplicate reference pairs for
  combined and external-only scenarios in
  `results/reference/tables/20_selections.csv` reproduce to absolute
  errors below 1.1e-21 and 7.7e-17, respectively.

Run with Python 3, NumPy, SciPy, pandas:

```bash
PYTHONDONTWRITEBYTECODE=1 python analytic_kernel_inputs/joint_ack_investigation/investigate_joint_ack.py
```

Outputs: `joint_horizon_metrics.csv`,
`first_delivery_decomposition.csv`, `joint_blocks.csv`,
`bridge_samples_logs.csv`, `selected_event_metrics.csv`, `results.txt`.
This rebuild uses the original 512-path paired-source bridge estimator,
with the original seeds, exact endpoint law and path-product weighting.
All mathematical recursions, moments, and derivatives below are exact
**for the finite sampled joint kernel** (up to numerical rounding).
This is NOT an exact population joint-occupation integral or deterministic
replacement for the original DATA/ACK bridge estimator. The binary fixture
was not downloaded; this is a reproduction from the original generation
algorithm, archived inputs, and the parity evidence above.

## Reduced recursion and first-delivery cohort decomposition

Let z=(X,Y) denote the four-state RF boundary, and P the exact joint RF
transition matrix. The following blocks are 4x4 matrices for a given
channel, with each entry weighted by P(z,z') and the conditional bridge
expectation (using paired external/local paths by index). The potential
packet-error probabilities d and a are DATA and ACK respectively;

  g = (1-d)+alpha*d.

  F = P E[d],                  M = P E[(1-d)a],

  S = P E[(1-d)(1-a)],          V = P E[1-g(1-a)],

  Z = P E[g(1-a)].

F+M+S=P and V+Z=P, entrywise. M is first valid DATA followed by a missed
response, with no alpha factor because valid DATA is always recognized.
V is persistence of delivered-but-not-confirmed (R); Z is confirmation
from R. U is not delivered, C is delivered and confirmed/absorbed.

Let u_j,r_j be RF-state row vectors at entry to opportunity j (1-based).
u_1 is stationary and r_1=0. The eight transient-state masses satisfy

  u_(j+1)=u_j F_j,

  r_(j+1)=r_j V_j + u_j M_j.

The reduced recursion and an independent full 12-state recursion match
for all evaluated events. The contribution to R at opportunity i
originating from first delivery and missed ACK at j<i is

  u_j M_j V_(j+1) ... V_(i-1).

Summing these disjoint first-delivery cohorts gives the R-entry vector.
Their sums over subsequent opportunities give the expected duplicate
attempt contribution from each first-delivery stage. A DATA miss
probability is the terminal U mass; confirmation miss is U+R.
The original model has no positive confirmation of an undelivered
payload.

## Duplicate counts and sensitivity checks

For m=4 planned opportunities, let Ndup be duplicate DATA attempts,
counted when entering an opportunity in R (even if that attempted
duplicate DATA is corrupt). At most three duplicates are possible.
For k=1,2,3,

  P(Ndup>=k) = sum_(j=1)^(m-k) u_j M_j V_(j+1) ... V_(j+k-1) 1.

This tail has an empty persistence product when k=1. A missed ACK after
first delivery at the final opportunity cannot induce a subsequent
duplicate, so the first tail is not the total missed-first-ACK mass.

The mean is sum_k P(Ndup>=k), and the second moment is
sum_k (2k-1) P(Ndup>=k). Variance is the second moment minus squared mean.
A separately count-augmented 12-state PMF recursion independently
matches all three tails, means and second moments. The reported horizon
mixture variance uses the uniformly offered payload over the 50-event
horizon; mean of per-event conditional variances is supplied separately.

Larger alpha (recognition probability after corrupt DATA) reduces V
because partial V / partial alpha = -P E[d(1-a)] <=0; M is independent of
alpha. Hence terminal R and expected duplicate attempts cannot increase.
The first duplicate tail is invariant to alpha. For a controlled extra
ACK corruption probability eta, replace a by a+eta*(1-a).
Then partial M/partial eta and partial V/partial eta are nonnegative,
so R and duplicates cannot decrease. Analytical derivative recursions
are checked against finite differences. The DATA kernel F and terminal
U remain the same under all ACK/alpha treatments, including toggling
collocated interference because the latter affects only the phone ACK
receiver in this model.

Diagnostics: ideal ACK (a=0); external-only (collocated ACK fraction
set to zero while preserving the same X paths); original combined
nominal; controlled combined local stress (+6 dB collocated leakage and
6 dB full-busy desensitization); and extra ACK corruption eta=0.1.
Nominal external-only and combined use alpha=0,0.5,1; other diagnostics
use alpha=0.5. These are fixed-map comparisons, not hardware results
or a controller rerun.

### Representative H=50, start 1000, all37

| ACK conditions | alpha | P(Ndup>=1) | P(Ndup>=2) | P(Ndup>=3) | mean | variance |
|---|---:|---:|---:|---:|---:|---:|
| Ideal | 0.5 | 0 | 0 | 0 | 0 | 0 |
| External-only | 0.5 | 0.00737323 | 0.000369848 | 0.0000310822 | 0.00777416 | 0.00857775 |
| Combined | 0 | 0.04205970 | 0.00851910 | 0.00188223 | 0.05246104 | 0.07427602 |
| Combined | 0.5 | 0.04205970 | 0.00739101 | 0.00164749 | 0.05109821 | 0.06985917 |
| Combined | 1 | 0.04205970 | 0.00626291 | 0.00143651 | 0.04975913 | 0.06555503 |
| Combined local stress | 0.5 | 0.04713824 | 0.01038430 | 0.00269299 | 0.06021553 | 0.08813018 |

All use identical DATA miss risk 0.09863268 ppm; the large differences in
duplicate tails arise from reverse-link confirmation failures. Under
combined nominal alpha=0.5, 907.99572 ppm are delivered yet unconfirmed
at the horizon end, despite extremely low DATA miss risk. At start
57344, combined nominal all37 DATA miss is 134.0718 ppm; K36 exclude1
reduces it to 0.024467876 ppm and terminal R to 221.56473 ppm, with
mean duplicates 0.041964532. These numerical values are the original
finite sampled kernel's forecast, not measurements.
