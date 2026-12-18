# Stage 23 · When does persistence-aware hopping help?

At **2 ms** external Wi-Fi correlation time, B5-R averaged **7.05 expected deadline misses per million payloads**, compared with **11.07 for B2-A**. B5-R had lower mean risk in 17 of the 21 new identifier–phase pairs and higher risk in four. Most of the difference came from events where B5-R excluded one channel while B2-A kept all 37. The advantage was small and uncertain at 0.25 ms and larger at 8 ms.

[Executed notebook](../notebooks/07_Robustness.ipynb) · [Study design](STAGE23.md) · [Exact protocol](../scripts/stage23/protocol23.json) · [Tables](../results/stage23/) · [Tests](../tests/test_stage23.py) · [Validation and commands](STAGE23_VALIDATION.md)

![Twenty-one paired link differences and history-level intervals for risk and reduced-map use](../results/stage23/23_robustness.png)

[Vector figure](../results/stage23/23_robustness.svg). Both panels show B5-R minus B2-A. Gray points are link means. Diamonds and pointwise intervals use 32 paired histories. The narrowest intervals at 0.25 ms fit largely inside their markers. Panel (a) favors B5-R to the left of zero. Positive values in panel (b) indicate more time with one channel excluded.

## 1. What was compared

The [runner](../scripts/stage23/run23.py) uses the reviewed v1.0.0 implementation at `e50c036de1d36d10fa1fbd8730b45833dc0fbc15`. Eight hopping identifiers, four reflected-path phases and three external correlation times give 96 stationary combined S0 settings. Both adaptive methods use the same bank, 50-event horizon, risk target, lag and restoration guard. B2-A multiplies marginal errors. B5-R models persistent activity across ordered attempts. Both use marginal errors recalibrated at each phase and persistence level. B0 keeps all channels.

All [schedules](../results/stage23/schedule_lock.json) were fixed before held replay. Full evaluation used PCG64 master seed 23012027. No anchor or smoke observation entered the analysis. Each link and policy received the same paths and indexed packet draws for a given persistence level and history. The 32 history indices are reused across all conditions. The [plan lock](../results/stage23/plan_lock.json) and [completion record](../results/stage23/completed.json) identify the code, inputs and result hashes.

For link $g$, history $j$ and controller $p$, let $R_{gjp}$ be the mean conditional probability of failing to receive DATA by the deadline, averaged over all 6,000 events including startup and tail. For each persistence level and subset $G$, [the paired calculation](../scripts/stage23/analysis23.py) forms

$$
d_j = \frac{10^6}{|G|}\sum_{g \in G}
 (R_{gj,\mathrm{B5\text{-}R}} - R_{gj,\mathrm{B2\text{-}A}}),
\qquad
\bar d \ \pm\ t_{0.975,31}\,s_d / \sqrt{32}.
$$

Here $s_d$ is the sample standard deviation of the 32 differences. The primary subset has both a new identifier and a new phase, so $|G|=7\times3=21$. Each time level contributes 672 one-minute sessions and 4,032,000 payload positions per policy in this subset. Each cell uses 192,000 positions per policy. Repeated use of histories makes the 9,216 full session rows dependent.

## 2. Differences across the 21 new links

All risks, differences and interval endpoints below are expected misses per million payloads. Counts in the final two columns classify unrounded means as lower / tied / higher under B5-R. These signs describe means, without a significance filter.

| External correlation | B0 | B2-A | B5-R | Paired difference [95% interval] | Median link | Links / 21 | Histories / 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.25 ms | 498.227 | 8.090 | 8.065 | −0.025 [−0.077, +0.026] | 0.000 | 8 / 11 / 2 | 11 / 18 / 3 |
| **2 ms, primary** | **427.148** | **11.073** | **7.050** | **−4.024 [−5.285, −2.762]** | **−3.327** | **17 / 0 / 4** | **30 / 0 / 2** |
| 8 ms | 537.543 | 20.516 | 11.715 | −8.801 [−10.311, −7.291] | −7.557 | 19 / 0 / 2 | 32 / 0 / 0 |

**Long minus short.** Subtracting the 0.25 ms difference from the 8 ms difference within each history gives **−8.776 [−10.270, −7.281]**. All 32 contrasts were negative. [Matched contrasts](../results/stage23/23_interaction_blocks.csv) · [Intervals](../results/stage23/23_interaction.csv)

**Expected and sampled counts.** The expectation sums conditional receiver risks. The second number counts actual simulated erasures using the paired packet draws. These are distinct outcomes on the same 4,032,000 positions per column and time level. The difference in sampled counts can be noisy.

| External correlation | B0 expected / sampled | B2-A expected / sampled | B5-R expected / sampled |
|---|---:|---:|---:|
| 0.25 ms | 2,008.85 / 2,000 | 32.62 / 26 | 32.52 / 26 |
| 2 ms | 1,722.26 / 1,770 | 44.65 / 45 | 28.42 / 24 |
| 8 ms | 2,167.37 / 2,214 | 82.72 / 79 | 47.23 / 54 |

[Policy sessions](../results/stage23/23_sessions.csv) · [Link estimates](../results/stage23/23_cells.csv) · [History means](../results/stage23/23_blocks.csv) · [Summary](../results/stage23/23_summary.csv)

## 3. Where the ranking changes

Across the three new phases, all seven new identifiers had negative average differences at 2 ms. The phase-specific means across identifiers were **−9.670, +0.990 and −3.390** for offsets 1, 2 and 3 quarter turns from 0.8 rad. Seven of the 21 individual pointwise intervals were entirely negative and 14 included zero. No individual interval was entirely positive. The three largest favorable differences accounted for 40% of the sum of the favorable magnitudes. The pattern extends across identifiers but varies substantially with phase.

| External correlation | Most favorable ID, phase index | Difference | Least favorable ID, phase index | Difference |
|---|---|---:|---|---:|
| 0.25 ms | 0x2AA6, 3 | −0.531165 | 0x36D2, 3 | +0.000203 |
| 2 ms | 0x24F9, 1 | −13.082796 | 0x36D2, 2 | +5.205031 |
| 8 ms | 0x8E46, 1 | −29.422198 | 0xB6D4, 2 | +5.196913 |

- **Short exposure.** Eleven ties had identical active maps for all 192,000 positions in each link. The small mean difference came almost entirely from 0x2AA6, phase 3. History 28 contributed a −16.997 per-million session difference with zero sampled misses for either adaptive policy. All 21 link intervals included zero. This does not establish statistical equivalence.
- **Primary reversals.** The four positive differences were +0.00246 (0x8E46, phase 2), +1.85273 (0x24F9, phase 2), +0.41822 (0x7C62, phase 3) and +5.20503 (0x36D2, phase 2). Across the 21 links, histories 1 and 25 had positive mean differences. The range over histories was −13.107 to +4.133.
- **Largest adverse difference across all 96 settings.** At 0x36D2, phase 2 and 2 ms, risk rose from 6.391 to 11.596 per million. The difference interval was [−5.411, +15.821]. B5-R had lower risk in 18 histories and higher in 14. History 1 alone had a +166.569 session difference, including +166.576 from 100 events when only B2-A excluded a channel. That minute had one sampled B2-A miss and two B5-R misses. No other history on this link had an increase above 0.036 per million. The extreme history stays in every estimate.
- **Long exposure.** The two positive link differences were +5.197 and +0.007, both at phase index 2. For 0xB6D4 the interval was [−5.418, +15.812]. The large positive contribution in history 26 occurred with different single exclusions. Twelve of the 21 link intervals were entirely negative.

### Other fixed subsets

Each entry is a signed B5-R minus B2-A difference per million and a pointwise 95% interval. The full 32-link grid represents 6,144,000 positions per policy per time. The original geometry has 192,000, with fresh draws. All subsets still have 32 matched histories.

| Subset | 0.25 ms | 2 ms | 8 ms | Long minus short |
|---|---:|---:|---:|---:|
| All 32 links | −0.024 [−0.062, +0.014] | −4.713 [−5.584, −3.842] | −9.234 [−10.505, −7.963] | −9.210 [−10.476, −7.944] |
| Original geometry | +0.029 [−0.030, +0.089] | −6.525 [−11.723, −1.328] | −17.798 [−25.743, −9.853] | −17.827 [−25.773, −9.881] |

## 4. What the lower average risk costs

The table uses 672 minutes per adaptive policy per time level. Changes and fallback decisions are means per minute, with 120 assessments per minute. DATA and duplicates are expected transmissions per 1,000 generated payloads. An ACK loss can generate duplicates even when the payload arrived.

| Correlation | Policy | Time on 36 (%) | Mean enabled | Changes/min | Fallbacks/min | DATA/1,000 | Duplicates/1,000 |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.25 ms | B2-A | 49.670 | 36.503 | 51.597 | 1.027 | 1,218.132 | 53.824 |
| | B5-R | 49.672 | 36.503 | 51.603 | 1.027 | 1,218.127 | 53.824 |
| 2 ms | B2-A | 46.250 | 36.538 | 48.692 | 0.853 | 1,174.401 | 37.712 |
| | B5-R | 50.323 | 36.497 | 52.064 | 1.054 | 1,173.655 | 37.718 |
| 8 ms | B2-A | 46.056 | 36.539 | 48.484 | 0.839 | 1,167.926 | 35.025 |
| | B5-R | 51.006 | 36.490 | 52.579 | 1.118 | 1,167.191 | 35.060 |

At 2 ms B5-R spent **4.073 percentage points more** on 36 channels [3.860, 4.286]. The difference was positive for 20 of 21 links. Changes rose by 3.372 per minute. The two methods recorded 573 and 708 fallbacks respectively over 80,640 assessments each. These continue at minimum modeled risk when the bank fails. They do not certify feasibility. B5-R used slightly fewer total DATA attempts, with slightly more duplicates. The change in reduced-map time was +0.0025 points [−0.0026, +0.0075] at 0.25 ms and +4.950 [4.672, 5.228] at 8 ms.

### Active maps and risk

[Event partition](../results/stage23/23_mechanism.csv). Counts and shares refer to 2 ms. Each contribution uses all 4,032,000 positions at its own time level as denominator, including events outside that row. Columns sum to the paired difference before rounding.

| Maps in force | Events at 2 ms | Share (%) | 0.25 ms | 2 ms | 8 ms |
|---|---:|---:|---:|---:|---:|
| Same map | 3,577,085 | 88.7174 | 0 | 0 | 0 |
| Only B5-R excludes | 180,860 | 4.4856 | −0.025294 | −3.529915 | −7.829294 |
| Only B2-A excludes | 16,625 | 0.4123 | +0.000010 | −0.026248 | −0.499544 |
| Different single exclusions | 257,430 | 6.3847 | −0.000019 | −0.467512 | −0.472233 |

At 2 ms, the B2-A full / B5-R reduced category accounts for about **88% of the net difference**. It combines choice, timing and prior controller state. This breakdown cannot isolate a causal effect of forcing a particular exclusion.

### Static diagnostic

At 2 ms across the new links, the common Markov screen passed 1,323,156 B2 and 1,364,329 B3 selections among 1,376,256 overlapping link-start windows. Unavailable selections numbered 9,816 and 11,927 respectively. Among 41,173 additional B3 passes, 41,156 involved full versus reduced maps and 17 involved different exclusions. Under the separate fixed-36 restriction the pass gap was 146. [All-start coverage](../results/stage23/23_coverage.csv) uses B3's own scoring model. Held radio replay supplies the delivery comparison.

## 5. Scope

These exploratory results condition on four two-path phases, eight identifiers, one stationary regime, fixed calibration and known source statistics. Longer persistence changes partial packet overlaps and marginal packet errors alongside temporal dependence. The contrast cannot isolate correlation alone. Pointwise intervals quantify variation across the paired histories on this fixed grid. They do not sample a population of devices, establish a universal advantage, certify smaller maps, or measure sustained audio loss, listening quality or hardware performance. The frozen Stage 22 audio results retain their original scope.
