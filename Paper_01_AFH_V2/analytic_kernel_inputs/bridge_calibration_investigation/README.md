# Finite conditional-bridge calibration and deadline-risk propagation

This private analytical experiment reproduces the original paper's nominal
external-source **DATA** kernel, measures its finite conditional-bridge
calibration error against independently integrated exact matrices, and
constructs rigorous model-conditional probability bounds. It does not
replace published results, rerun map selection or the controller, or change
remote files.

## Provenance and run

Pinned original repository:
https://github.com/majid-moradikia/Wireless_Research/tree/03428ec9750bfe805c88d6cbbe6786ff06918fc7/Paper_01_AFH

- `configs/pilot.json` specifies nominal pi=0.1, tau=2000 us, DATA
  560 us, full subevent 1000 us, ACK 710–790 us, four planned
  opportunities, 512 accepted bridge paths per positive endpoint pair,
  external calibration seed 2001, and a 50-event horizon at counter 1000.
- `src/afh/interference.py::bridges` is the original scalar exponential
  CTMC conditional-endpoint rejection sampler. The experiment implements
  only its valid-input core. Independent parity testing against the exact
  connector-retrieved pinned Python source verified identical DATA and ACK
  occupation arrays, and attempted-path counts, for all 12 N×endpoint
  groups. No original source file is duplicated here.
- `src/afh/phy.py::Radio.eval`, `lookup` and `per` define the DATA
  SINR and PER. The experiment reuses the archived exact channel powers
  in `../20_channel_link_external_only.csv`, the original 560-bit rows
  and Jeffreys PER values in `../paper01_gfsk_per.csv`, and the
  original logit interpolation versus SINR dB with constant endpoints.
  Original channel and fixture hashes are in
  `../README_validation.md`.
- `../analytic_actual_per_validation.csv` supplies independently
  integrated exact 2-ms DATA F matrices for error validation only.
- `../20_marginal.csv` is the original 512-bridge archive. Reproduced
  stationary DATA marginals agree to max absolute 2.22e-15 probability,
  even though the original binary bridge fixture was not fetched.
- Reuse the CSA #2 valid-input core in
  `../correlation_investigation/investigate_correlation.py`.
  The primary all37 map and three original external-only fixed-K=36 maps
  from `results/reference/tables/20_selections.csv` are evaluated:
  B1 `m1ffffffffd` (exclude 1),
  B2/B3 `m1ffffffffb` (exclude 2),
  B4 `m0fffffffff` (exclude 36).
  B4 is a duplicate-cost-priority policy, so its risk need not be smallest.
  The specified candidate maps are not reselected here.

Python 3, NumPy, and SciPy are required; the exact validation matrix table
and inputs must already exist (see `../README_validation.md`). Run:

```bash
PYTHONDONTWRITEBYTECODE=1 python analytic_kernel_inputs/bridge_calibration_investigation/investigate_bridge_calibration.py
```

The script creates `kernel_summary.csv`, `kernel_cells.csv`,
`bridge_sample_logs.csv` (occupation stats, attempts, sample hashes),
`map_risk_summary.csv`, `event_risks.csv`,
`paired_map_differences.csv`, and `results.txt`. All risk columns in
ppm are probability times 1,000,000, i.e. **expected misses per million
offered payloads**, not observed event counts.

## Sampling and confidence construction

For an endpoint pair (x,y), accepted bridge DATA occupation fractions U_j
are IID from the model's conditional distribution given X_0=x, X_Delta=y.
Rejection sampling preserves that conditional law; the accepted values are
independent of the reject counts. Each of the four groups has N accepted
samples. The exact 2×2 endpoint transition matrix P is **not** estimated.
The estimator of each channel's failure transition is

  Fhat_k(x,y) = P(x,y) mean_j d_k(U_j).

New N=2048 and N=8192 are diagnostic, generated using the same original seed
and algorithm as N=512. The generator restarts at seed 2001 for each N,
then consumes the four endpoint groups in the original order. Because
group rejection counts change, these whole sample banks are not generally
nested and are not independent across N.

Use total alpha=0.05 simultaneously across **all three** N values, all
channels, and all endpoint groups. Allocate alpha_N=alpha/3 by union
bound; split alpha_N equally between two valid interval methods:

1. **Support-scaled two-sided empirical Bernstein.** The response d_k(u)
   is monotone in u; true support is [a_k,b_k]=[d_k(0),d_k(1)], not
   the empirically observed sample range. Only 10 channels have
   b_k-a_k>0 (40 nonconstant cells). For each N, let
   delta_cell=(alpha_N/2)/40. With unbiased sample variance s², the
   two-sided confidence radius is

   sqrt(2 s² log(4/delta_cell)/N)
   + 7 (b_k-a_k) log(4/delta_cell)/(3(N-1)).

   This follows by affine support scaling and applying the one-sided
   theorem to both signs (or X and 1-X), then union bounding.
   Reference: Maurer and Pontil,
   [Empirical Bernstein Bounds and Sample Variance Penalization,
   Theorem 4](https://arxiv.org/abs/0907.3740) (2009).
2. **Shared-occupation DKW.** For the empirical CDF of U in each
   group, the Dvoretzky–Kiefer–Wolfowitz–Massart inequality gives a CDF
   radius eps=sqrt(log(8/(alpha_N/2))/(2N)), union-bounding over four
   groups. It holds regardless of atoms or continuity. Because d_k is
   monotone, the same occupation CDF band transfers to every channel
   response d_k(U) (including plateaus), avoiding a channel-count
   union penalty. Integrating the clipped empirical CDF bands is
   equivalent to removing eps mass from the empirical upper tail to
   a_k for a lower mean and from the lower tail to b_k for an upper
   mean. This is at least as tight as simply using eps*(b_k-a_k).
   Reference: Massart, "The tight constant in the Dvoretzky-Kiefer-Wolfowitz
   inequality," Annals of Probability, 18(3), 1269–1283 (1990),
   https://doi.org/10.1214/aop/1176990746.

Intersect both confidence intervals and the known support. Multiplying
each component by its exact P(x,y) yields F_L<=F<=F_U componentwise with
at least 95% joint coverage under the model and IID accepted-bridge
sampling. Channels sharing the same paths are not assumed independent;
neither are estimators at different N. A union bound requires neither of
those independence assumptions. This is a finite-sample theoretical
coverage statement over stochastic calibration draws, not inferred
coverage from one reproducible seed.

## Risk propagation

All F entries and initial/terminal vectors are nonnegative. Thus
for every ordered hop sequence s=(k_1,...,k_m), simultaneously,

  pi F_L,k1 ... F_L,km 1 <= R_D(s) <= pi F_U,k1 ... F_U,km 1.

The same containment follows for the horizon average, without an
additional union penalty over events or maps. A candidate-map feasibility
test can certify its mean risk if the upper bound is below epsilon.
For this experiment epsilon=1e-4, i.e. 100 ppm. All tested fixed-map
upper risk bounds are much smaller.

For stronger map comparisons, cancel identical ordered-hop-sequence
multiplicities from the difference between the two horizon averages.
If c_s is the remaining signed multiplicity divided by H, then
the lower bound is sum_{c_s>0} c_s R_L(s) + sum_{c_s<0} c_s R_U(s)
and the upper bound reverses L/U. No new confidence budget is needed,
and no between-map independence is assumed. For instance, B1 K36 vs
B2/B3 K36 cancels 43 of the 50 sequence multiplicities and already
certifies the risk ordering at N=512; B2/B3 K36 vs B4 K36 cancels 37
and certifies the lower risk of B2/B3 at N=2048.

An additional **oracle-only** diagnostic applies the exact telescoping
matrix product identity to Fhat-F, taking absolute values of the changed
factor and retaining nonnegative prefix/suffix products. It is not a
practical confidence interval because it needs the exact unknown F.
It demonstrates how actual component errors propagate, including
cancellation, much more realistically than a single global max-norm
error times the number of hops.

## Representative results

All 444 kernel-cell estimates and 600 event-risk evaluations were inside
the joint bounds when checked against independently integrated exact F.
This was one fixed seed at three N values, so it is a numerical validation,
not an empirical coverage study or a claim that realized error decreases
monotonically. Selected results in ppm:

| N per endpoint pair | all37 risk estimate | all37 exact | simultaneous CI | B2/B3 K36 CI |
|---:|---:|---:|---:|---:|
| 512 | 0.0986326800 | 0.0983166367 | [0.0849121151,0.1254926640] | [0.0632084824,0.0956029857] |
| 2048 | 0.0988436908 | 0.0983166367 | [0.09257777,0.1076649] | [0.06894963,0.08124069] |
| 8192 | 0.0982376936 | 0.0983166367 | [0.09476095,0.1016416] | [0.07059499,0.076206] |

No real hardware, PER calibration uncertainty, unknown traffic parameters,
model mismatch, uncertain P, joint DATA/ACK kernel, response confirmation,
duplicate-cost, or adaptive-controller inference is covered by these
intervals. The bounds certify risk of the specified synthetic mathematical
model only. They do not certify a candidate as the global optimum outside
the evaluated fixed maps.
