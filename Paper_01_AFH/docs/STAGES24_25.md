# Stages 24 and 25 · Does correlation change the map choice?

A phone can avoid risky transmissions just by excluding a channel more often. Stage 24 asks whether accounting for correlated Wi-Fi activity still helps when a simpler controller spends about the same time with one channel excluded. Stage 25 asks which errors in the information available to the phone help or hurt each method. Both are exploratory simulations of delivery by a deadline.

## Start here

- Read [the Stage 23 setup](STAGE23.md) and [the fixed design](../scripts/stage24_25/protocol.json). Start from commit `41f2cc1558e1027b204266f0dec77bb5a5ad22f2` or a compatible descendant with the original study intact.
- To inspect saved results, start [Notebook 08](../notebooks/08_Threshold_and_Mismatch.ipynb) in the project environment. The reader uses `results/stage24_25/` by default. To inspect another full run, set `PAPER01_STAGE2425_DIR` to its absolute path before starting the kernel.
- To reproduce the experiment, use the Python 3.12 environment described in the project README with the project installed in editable mode. No recorded audio, native codec, raw Wi-Fi capture, hardware or network access is needed for the simulation itself.

## Reproduce from PowerShell

Use the Paper_01_AFH directory in a clean checkout. Set $python to the absolute path of its environment's python.exe. Choose unused output names each time. Stop and diagnose any command with a nonzero exit code. Keep assertions enabled.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
& $python -B scripts/verify_results.py --mode reference
& $python -B -m pytest -q tests/test_stage23.py
& $python -B scripts/stage24_25/test_policy.py
& $python -B scripts/stage24_25/test_traffic.py
& $python -B scripts/stage24_25/test_erlang.py
& $python -B -u scripts/stage24_25/run.py --mode smoke --out results/generated/s2425-s1 --jobs 1
& $python -B -u scripts/stage24_25/run.py --mode full --smoke results/generated/s2425-s1 --out results/generated/s2425-f1 --jobs 2
& $python -B scripts/check_stage24_25.py results/generated/s2425-f1
```

The smoke test has one link, two histories and 62 session rows. It checks execution only. The full run verifies the smoke manifest against the active code and generates its own calibration and 20,832 session rows. Use one worker for low memory or up to eight if resources allow. A failed or interrupted run should be preserved for diagnosis. Rerun in a fresh directory. After a source change, start again with the tests and a new smoke run.

The controller is evaluated on held radio paths generated separately from calibration. The runner checks old file hashes and replays 64 archived sessions as an anchor. The independent checker regenerates the two original controllers' nominal schedules on all 21 evaluation links and verifies the 42 archived schedule hashes and 1,344 individual traces. The full run uses fresh radio histories, so it need not duplicate Stage 23 outcome averages.

## Shared system

Each one-minute session contains 6,000 offered payloads. Each 10 ms event offers four transmissions 1 ms apart before a 4 ms deadline. A successful confirmation can suppress further attempts. One failed attempt does not by itself lose a payload. A missed ACK can lead to duplicate DATA even after successful delivery. Only the evaluator knows that outcome.

- Use the existing ordered CSA #2 hops for each of 38 candidates, comprising all 37 data channels or any single exclusion. The phone scores the next 50 events from activation. Every 50 events it selects the largest feasible map, then the one with the lowest estimated receiver risk, with the original deterministic tie rule. With no feasible candidate it picks the least risky fallback.
- A change takes effect five events later. When the current reduced map is feasible, restoration requires two successive qualifying assessments at 80% of the internal threshold. The original urgent-change and fallback rules still apply. Count 120 decisions. Count 119 complete, nonoverlapping activation windows, excluding the first five and last 45 payloads from window statistics only. Whole-session risk and exclusion time include all 6,000 positions.
- External Wi-Fi at 2412 MHz affects DATA and ACK. Collocated Wi-Fi at 2437 MHz affects reception at the phone. The two underlying processes are independent. Nominally each is busy 10% with a 2 ms correlation time. For exponential ON and OFF times the mean ON time is τ/(1−p) and OFF time is τ/p. The S2 gates can mask either source without resetting it. The DATA delivery objective does not optimize ACK overhead. Report that overhead separately.
- Pair methods on each connection identifier, reflection phase, event counter, interferer history and packet random stream. For evaluation use Stage 23 uid 1–7, each at 0.8 radians plus one, two or three quarter turns. Start history j at 2048j modulo 65536 for j = 0,…,31. Smoke and full seeds are 25012410 and 25012411. Full evaluation has 21 × 32 × 6,000 = 4,032,000 payload positions per case and policy. These positions share histories.

## Stage 24 · A stricter threshold for the simpler controller

| Policy | How it scores four attempts | Internal threshold |
| --- | --- | --- |
| B2-A | Treat attempts as independent | ε |
| B5-R | Account for shared external Wi-Fi activity within the event | ε |
| B2-M | Same model as B2-A | λ ε, chosen to match time on 36 channels |
| B2-U | Same model as B2-A | λ ε, chosen to match map changes per minute |

The common evaluation target ε = 0.0001 means 100 expected deadline misses per million payloads. Only the internal threshold and its restoration margin vary. All methods see the same candidate bank, activation lag and clock.

1. Construct seven new connection identifiers from the deterministic hashes in [models.py](../scripts/stage24_25/models.py). Use the same three phase offsets with starting counters 2048j + 1024. Identifiers and initial counters are disjoint from evaluation. Physical models and some frequencies are shared.
2. On this calibration grid, sweep λ = 0.01, 0.02, …, 1.00. Average time on 36 channels and changes per minute across starts and links. No delivery outcome, sampled packet loss or held-link score enters calibration.
3. For B2-M minimize the absolute gap to B5-R in mean time on 36 channels. Break ties by the change-count gap and then the largest factor. Reverse the first two criteria for B2-U. Round the gaps to 12 decimal places for comparison. Freeze both factors before evaluation.
4. Report the held nominal gaps. Mean balance tolerances are one percentage point of time for B2-M and one change per minute for B2-U. Outside tolerance, report the residual imbalance and retain the frozen factor. These controls do not guarantee equal energy, identical maps or balance on every link. The held model curve is diagnostic only.

## Stage 25 · Sensitivity to assumptions

Keep B2-A, B2-M and B5-R. Use the same frozen B2-M in every case. Only the named input changes from nominal. B2-U is a secondary nominal control.

| Case | Physical simulation | Information used for the decision |
| --- | --- | --- |
| low_p, high_p | External busy fraction 10% | Assume 5% or 15% |
| short_tau, long_tau | External correlation time 2 ms | Assume 1 or 4 ms in the traffic model |
| fade_error | Original two-path response | Add 15° to the reflected path phase in the assumed response |
| switch_current | S2 with randomized starting offset | Observe the current gate state at assessment |
| switch_delayed | Same changing gates, propagation and draws | Observe the gate state 50 events earlier, using the initial observation at startup |
| gamma | Erlang-2 external ON times with unchanged mean ON and exponential OFF times | Use the original exponential model |
| high_load | External busy fraction 25% | Correctly assume 25% as a load control |

The S2 pattern repeats every 200 events. Its regimes are neither source, external only, both, collocated only, then neither. Each controller holds the observed regime constant while scoring. Either can face a different regime at activation. Delayed information adds 500 ms to the age of the observation. The separate 50 ms activation delay applies to both. The gamma case uses a stationary start and a three-state evaluator in [erlang.py](../scripts/stage24_25/erlang.py). The controllers see the nominal law. In stress cases the operating costs can diverge. Report these differences alongside risk.

## Read the results

| Artifact | What to check |
| --- | --- |
| plan.json, anchor.json, completed.json | Run mode, environment, code digests, anchor and output checksums |
| calibration.csv, factor.json, curve.csv | Calibration sweep, frozen factors and separate nominal held model sensitivity |
| traffic.csv | Occupancy, dwell times, lag diagnostics, gate changes and shared path hashes for each history |
| sessions.csv | One row per case, link, history and policy, with schedule hash |
| cells.csv, blocks.csv | By-link results and comparisons reduced to the 32 paired histories |
| summary.csv, paired.csv | Absolute performance and B5-R minus comparator contrasts |
| 24_threshold, 25_mismatch | PNG and vector PDF figures. Intervals are pointwise |

**Primary outcome.** For each payload the evaluator conditions on its realized interference overlap and computes the probability it remains undelivered after the four opportunities. The session mean times one million is risk_ppm. The separate integer miss_count records sampled misses. miss_total sums those counts. The model_ppm column averages the evaluator's model probabilities under the specified traffic law and true gates for the selected schedule. Never convert these three quantities into one another.

**Window diagnostics.** pass_pct is the percentage of complete windows with common model risk at most ε. false_pass_pct is the percentage of all complete windows passing the controller's own test while failing that common check. overshoot_ppm averages positive excess over ε across all complete windows, with zero below target. held_exceed_pct and held_overshoot_ppm use conditional path probabilities. These are diagnostics of a model and a finite set of paths, without a guarantee for each payload or a device.

**Overhead.** frac36 is a fraction between zero and one. delta_frac36_pp uses percentage points. changes, fallback_count and guard_holds count decisions per minute. data, dup and response are expected transmissions per offered payload. actual_data and actual_dup use sampled outcomes. Unconfirmed deliveries can already have reached the receiver. Radio counts alone cannot quantify energy or listener experience.

**Inference.** First average B5-R minus B2-M over the 21 links within each history. Take the mean and a two-sided 95% Student interval over 32 paired history means with 31 degrees of freedom. Negative values favor B5-R on delivery risk. The sole primary comparison is nominal. Use Holm adjustment across the nine stress comparisons for B5-R versus B2-M. Other comparisons and the held sweep are descriptive. An interval spanning zero cannot establish equivalence. Uncertainty is conditional on the chosen links, counter starts, propagation assumptions and traffic generator. The evaluation reuses the Stage 23 link grid with fresh histories. It cannot establish results for unseen devices or perceptual audio quality.

## Code guide

[run.py](../scripts/stage24_25/run.py) checks inputs and orchestrates calibration and replay. [models.py](../scripts/stage24_25/models.py) constructs the hopping and risk tables. [policy.py](../scripts/stage24_25/policy.py) selects and restores maps. [traffic.py](../scripts/stage24_25/traffic.py) generates exposure and tracks delivery and confirmation. [evaluate.py](../scripts/stage24_25/evaluate.py) keeps assessment information separate from realized conditions. [report.py](../scripts/stage24_25/report.py) reduces the paired data and draws both figures. [check_stage24_25.py](../scripts/check_stage24_25.py) audits the full run and optionally compares aggregate results to another run after completion.
