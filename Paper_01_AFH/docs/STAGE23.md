# Stage 23 · How sensitive is AFH to the link and the duration of Wi-Fi bursts?

A phone can have several opportunities to send one audio payload before its deadline. A short burst may affect only one attempt. A long burst can span several attempts, even as Bluetooth changes frequencies. Which attempts are vulnerable also depends on the hop sequence and on which frequencies have a weak desired signal.

This simulation compares three controllers in the combined, stationary S0 environment.

| Controller | How it chooses the map |
|---|---|
| B0 | Keeps all 37 channels enabled. This provides context for the benefit of adaptation. |
| B2-A | Computes the risk of losing every opportunity by multiplying their individual error probabilities. |
| B5-R | Accounts for persistent external Wi-Fi activity across the same ordered opportunities. |

Both adaptive controllers use the same candidates, clock, risk target and restoration guard. They know the current model statistics. In each comparison the policies face the same underlying external and collocated Wi-Fi traffic and packet draws. The radio simulation computes outcomes after every map schedule has been fixed.

## Design fixed before the full run

The exact inputs appear in [protocol23.json](../scripts/stage23/protocol23.json). This is an exploratory extension after the original analysis. It does not represent formal preregistration. The 96 settings each combine one row from each of the following factors.

| Factor | Values | What varies |
|---|---|---|
| CSA #2 channel identifier | Original 0x305F and seven new 16-bit values | Ordered channel choices for each candidate map |
| Reflected-path phase | 0.8 rad plus 0, 1, 2 or 3 quarter turns | Locations of weak frequencies in the two-path response |
| External Wi-Fi correlation time | 0.25, 2 or 8 ms | How long activity persists at a fixed 10% stationary busy fraction |

The new IDs use the first four hex digits of SHA-256 of the UTF-8 text `Paper01-Stage23-CID-i` for i from 1 through 7, replacing the final i with the decimal index. The 32-bit simulator inputs encode those IDs by XOR of their two halves. The original 0x8E89BED6 is a reference test vector. The test inputs make no claim about access address assignment on production connections.

The direct path and reflected path share the original amplitude ratio 0.78, delay 70 ns and 2440 MHz reference. The nominal desired power is −83 dBm in both directions. Preserve the original normalization by 1 + 0.78². Mean power over the 37 sampled frequencies can vary with phase. The radio table reports the linear gain on every channel. Only phase varies in the propagation model, so the four patterns do not sample all physical environments.

### Wi-Fi exposure and timing

Both independent continuous-time ON/OFF sources remain enabled for the full minute. External Wi-Fi at 2412 MHz can affect both DATA and ACK. Collocated Wi-Fi at 2437 MHz affects reception at the phone through leakage and desensitization. Its correlation time stays at 2 ms. Within this model, changing the return link alone cannot change the receiver miss risk of a fixed schedule. It can affect duplicate attempts.

For busy fraction p = 0.10 and correlation time τ, transition rates from OFF to ON and ON to OFF are p/τ and (1−p)/τ. Keep the original exponential holds and stationary start. The mean ON duration is τ/(1−p), and the mean OFF duration is τ/p.

| External correlation time | Mean ON duration | Mean OFF duration | Activity correlation at 1 ms |
|---:|---:|---:|---:|
| 0.25 ms | 0.278 ms | 2.5 ms | 0.0183 |
| 2 ms | 2.222 ms | 20 ms | 0.6065 |
| 8 ms | 8.889 ms | 80 ms | 0.8825 |

Each simulated minute may differ from 10%. Retain every draw. The change in correlation time also changes partial overlap within packets and can change individual packet error probabilities. Rebuild both models using the same 512 conditional paths per supported endpoint pair, seeds 2001 and 2002 for the two sources. Verify the original bridges at 2 ms. The long-versus-short comparison measures sensitivity to burst persistence under these modeled conditions. It cannot separate changes in individual errors from changes in dependence.

### Controller and evaluation

- Keep the original LE 1M abstraction. Each 10 ms event offers four planned transmissions spaced 1 ms apart for one payload with a 4 ms deadline. Preserve the DATA and response windows of 560 and 80 µs, the 710 µs ACK offset, and recognition probability 0.5 after invalid DATA. A confirmed delivery can suppress later transmissions.
- Use all 37 channels and each of the 37 single exclusions. Apply the original risk target 10⁻⁴ to the next 50 events starting at activation. Use the maximum feasible channel count, then minimum estimated risk, then enabled-tuple order. Use the original minimum-risk fallback if the bank contains no feasible candidate. Never count a fallback as certification.
- Reassess every 50 events. Both ends activate a requested change five events later. The guard requires two qualifying assessments to restore the full map at 80% of the risk target, subject to the original urgent and fallback rules. The lag is a modeling choice.
- Each of 32 histories starts with all channels at counter 2048 × j, j from 0 to 31. Use modulo 65536. Include all 6000 events per minute in session risk, including the first five events and the tail. There are 120 decisions and 119 complete post-activation windows per minute.
- Each model scores all upcoming opportunities. The receiver risk calculation uses the probability of remaining undelivered through the four attempts. Only that risk affects these three policies. The unused forecast cost columns in the controller interface are filled with zeros. The held replay uses the full unreceived, received-unconfirmed and confirmed state recursion for actual costs.
- Use PCG64 streams indexed by master seed, history, stream and the inherited stream namespace 21. Masters 20261218, 23012026 and 23012027 belong to the historical check, software smoke test and full experiment respectively. The roles are external, collocated, DATA, ACK and recognition. For a given j the same base draws couple persistence levels. External holding times change with τ. Collocated paths and uniform planes stay identical. Packet draws are indexed by absolute event and subevent even if an earlier ACK stops transmission. No policy sees held draws or the hidden receiver state.

## How to read the results

**Primary comparison.** At the original 2 ms external correlation time, average over the 21 settings where both the identifier and the reflected-path phase are new. This excludes the entire original row and column. For each setting and history, compute one million times the difference between the two session means of conditional receiver miss probability, B5-R minus B2-A. A negative difference means lower expected risk under B5-R. The separate sampled counts can be much noisier.

Average the 21 differences within each j first. Report the mean of those 32 values and the approximate paired 95% Student interval with 31 degrees of freedom. Give the numbers of settings with lower, equal and higher mean risk, the median and the largest signed difference. A negative mean can coexist with adverse settings. Intervals describe variability across the paired simulated histories on the fixed counter grid, conditional on this model and calibration. They do not quantify uncertainty over devices, calibrated parameters or random links.

**Secondary comparisons.** Repeat at the other two correlation times and report the 8 ms difference minus the 0.25 ms difference within each history. Also show all 32 link configurations and the original link configuration with fresh draws. The 2 ms anchor run with historical draws stays outside these calculations. Treat secondary intervals as descriptive and pointwise. The grid does not support a universal or monotonic benefit.

**Cost of protection.** Report time using 36 channels, mean channel count, changes per minute, fallback frequency, expected DATA and duplicate attempts, and sampled misses. The paired event partition distinguishes identical maps, a full map under just one policy, and different single exclusions. Each contribution divides by all 6000 payloads. The four contributions sum to the session difference. This describes the realized map choices, including past controller decisions. It is not a causal estimate of forcing a particular exclusion.

**Static diagnostic.** For each setting compare unguarded B2 and B3 across every 16-bit start using a common Markov test on 50-event means. Report unavailable selections explicitly and keep the separate fixed-36 comparison distinct. These windows overlap. B3 directly uses the common scoring model, so any map passing under that model implies a feasible B3 choice. This diagnostic explains map selection. Held replay supplies the performance evidence.

**Scope.** These results concern transport before the deadline. The existing LC3 study remains limited to its original settings. This experiment does not test hearing, hardware, recovery of excluded-channel statistics, dynamic changes in the source regime, or all smaller maps. Longer Wi-Fi bursts alone cannot establish resilience to consecutive audio losses.

## Reproduction

Use the existing [installation guide](REPRODUCIBILITY.md) and Python 3.12 environment in the paper directory. The Stage 23 runner uses the small committed data fixtures, without downloaded traces or a native codec. The commands below use PowerShell. Choose fresh run names each time. The script will reject existing destinations.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
python scripts/verify_results.py --mode reference
python scripts/verify_results.py --mode quick
python scripts/stage23/analysis23.py
python -m pytest -q tests/test_stage23.py
python -u scripts/stage23/run23.py --mode anchor --out results/generated/s23-a
python scripts/stage23/check23.py results/generated/s23-a --mode anchor
python -u scripts/stage23/run23.py --mode smoke --out results/generated/s23-s
python scripts/stage23/check23.py results/generated/s23-s --mode smoke
python -u scripts/stage23/run23.py --mode full --anchor results/generated/s23-a --out results/generated/s23-f
python scripts/stage23/check23.py results/generated/s23-f --mode full
python scripts/stage23/plot23.py results/generated/s23-f
$env:PAPER01_STAGE23_DIR = (Resolve-Path results/generated/s23-f).Path
python scripts/execute_notebooks.py notebooks/07_Robustness.ipynb --cwd . --mode reference --output-dir results/generated/s23-book --require-png
Remove-Item Env:PAPER01_STAGE23_DIR
```

The runner prints each design and replay case. The anchor must match the original S0 schedules, sampled miss counts and session metrics. Its static check must reproduce 62,640 and 65,458 model passes. The smoke test uses two histories at the two extreme persistence levels. Neither enters the full analysis. Verify the exit code of each command before continuing.

## Files and units

| File in the full run | Meaning |
|---|---|
| 23_sessions.csv | 9,216 policy-session rows. Risk is a probability, miss_count is a realized count, data and dup are expected per payload, actual_data and actual_dup are sampled per payload. |
| 23_cells.csv | 96 settings. The paired effect and bounds are in expected misses per million. |
| 23_blocks.csv, 23_summary.csv | 288 history summaries and nine aggregate rows. Only one row is primary. Policy-prefixed miss_count values are mean counts per session. |
| 23_interaction_blocks.csv, 23_interaction.csv | Paired change in difference between long and short persistence, with 96 history rows and three aggregate rows. |
| 23_mechanism.csv | 12,288 signed contributions and event counts for four active-map cases. |
| 23_coverage.csv | 96 static all-start diagnostics. The fixed-36 columns refer to a separate restriction. |
| 23_radio.csv | 444 per-channel gains and error probabilities across four phases and three correlation times. |
| 23_traffic.csv | 96 path records with occupancy, mean complete dwell lengths, sampled 1 ms correlation and hashes. |
| plan_lock.json, schedule_lock.json, completed.json | Inputs and code digests, active schedule hashes and final table digests. |
| 23_robustness.svg, 23_robustness.png | Each gray dot represents one new identifier–phase combination. Blue diamonds and intervals summarize paired histories. |

Use [notebook 07](../notebooks/07_Robustness.ipynb) to trace the primary estimate from session rows. The original seven notebooks and original reference tables are a separate evidence set. The existing full-suite command covers the original studies. Stage 23 has its own runner.
