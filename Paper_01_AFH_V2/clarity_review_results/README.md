# Fixed-map reevaluation of Section VI-A prediction error

This is a private, read-only reevaluation of archived paired risk estimates, **not a rerun of map
optimization, controller decisions, receiver simulation, or audio evaluation**.

## Original and analytic inputs

* Git commit `03428ec9750bfe805c88d6cbbe6786ff06918fc7`, repository `majid-moradikia/Wireless_Research`.
  File `Paper_01_AFH/publication/example_primary.csv`, source Git blob `5bbaafa20a405e4a1e5aa787d9b92d9e928c3d4f`.
  The CSV lists 147 distinct locked map/counter combinations and the held 128-episode replay mean,
  marginal-IID and finite-bridge Markov scores. Local text copy is `example_primary.csv`
  (local SHA-256 1dd304b5bff2f436db4cb49775fd626ff7cc5d6d350bcccb7d19b6de80ef34de).
* `../analytic_kernel_inputs/analytic_actual_per_validation.csv` (SHA-256
  9a40722157d8371590a92933e8d67e0ad1dd6ebdacdac6aeb04fc147bd380f80), the independently verified
  exact 2-by-2 DATA matrices from the original power/PER tables. The CSV also contains other persistence
  values and finite-bridge and Monte Carlo comparisons; this script uses only the exact F matrices
  at nominal external persistence 2 ms.
* `../analytic_kernel_inputs/correlation_investigation/investigate_correlation.py` provides the prior
  checked CSA #2 and Markov score evaluator. The fixed nominal access address is 0x8E89BED6, the four
  opportunities use 1-ms subevents, and the horizon is 50 events. The original combined Wi-Fi case
  has identical DATA probabilities to external-only by the original topology. Using the DATA-only
  2-state marginal therefore preserves the modeled receiver deadline-loss metric. The stationary
  distribution is (0.9,0.1) and independent estimates use the same exact packet marginals as Markov.

## Reproduce

Run from the common research scratch root:
```
python clarity_review_results/rescore_primary.py
```
The code reads the above inputs, verifies 147 unique map/start pairs, expands each unchanged bitmask
and computes the same 50-event nominal hopping schedule. It evaluates the conditional deadline-miss
probability by a product of exact F matrices and, separately, the product of stationary DATA marginals
for each event. Event probabilities are averaged over the 50 events. Recomputed IID and Markov
scores are compared with the same archived mean conditional risk from the original independent
interference replay. No observations are added and replay means are not changed.

`rescored_primary.csv` preserves all original rows and adds the exact Markov and exact-marginal
independent risks, in probability units. The printed report is `rescore_primary.txt` (ppm).
The original and recomputed prediction MAEs are unweighted arithmetic means over the 147 **distinct
fixed pairs**, not policy averages or independent significance trials.

## Findings

- Archived finite-bridge independent / Markov MAE: 6.535179 / 2.515465 ppm.
- Recomputed exact-marginal independent / exact Markov MAE: 6.519102 / 2.506981 ppm.
- Relative MAE decrease: 61.5089% archived / 61.5441% recomputed.
- Maximum score shift from archive: 0.984899 ppm (independent), 0.968914 ppm (Markov).
- 0 of 147 classifications change at 100 ppm under either estimator.
- These fixed-pair results reinforce the original accuracy finding. They do not say that all
  65,536 counter selections, threshold-coverage counts, adaptive schedules, or matched controls
  remain unchanged under a deterministic implementation. Those need separately controlled reruns.
  Replay is under the shared synthetic radio model, not measured hardware.
