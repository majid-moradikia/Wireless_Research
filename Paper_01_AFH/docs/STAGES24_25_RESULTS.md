# Stages 24 and 25 · What remains after matching channel exclusion time?

A stricter threshold for the simpler controller closed **87.4% of the observed nominal gap** to B5-R on these fresh histories. With nearly identical time on 36 channels, B5-R averaged **8.503** expected misses per million and B2-M **9.155**. The paired difference of **−0.652** had a 95% interval of **[−1.498, +0.194]** and a two-sided **p = 0.126**. The remaining difference is uncertain. The strongest reversal occurred when the estimated reflection phase was 15° too high.

[Notebook 08](../notebooks/08_Threshold_and_Mismatch.ipynb) · [Protocol guide](STAGES24_25.md) · [Fixed design](../scripts/stage24_25/protocol.json) · [Windows validation](STAGES24_25_VALIDATION.md) · [Local tables and plots](../results/stage24_25/)

## Stage 24 · Matching two operating costs

[Stage 23](STAGE23_RESULTS.md) compared B5-R, which models shared external Wi-Fi activity across attempts, with B2-A, which multiplies individual error probabilities. B5-R also excluded a channel more often. The new study asks how much of the delivery difference remains when a stricter threshold brings the simpler controller closer to B5-R's operating costs.

The [calibration](../results/stage24_25/calibration.csv) used seven separate identifiers, three phases and 32 offset starting counters. It measured only predicted map use and changes. Of 100 candidates, the [frozen factors](../results/stage24_25/factor.json) were **0.40 for B2-M** and **0.41 for B2-U**. Only the internal threshold and its restoration margin changed. All policies faced the same common model target of 100 expected misses per million. The held [model curve](../results/stage24_25/curve.csv) played no role in choosing the factors.

| Calibration quantity | B5-R target | B2-M | B2-U |
|---|---:|---:|---:|
| Time on 36 channels (%) | 50.5335 | 50.5558 | 50.3837 |
| Changes per minute | 52.1890 | 52.4524 | 52.1815 |

![Two calibration curves above paired risk and exclusion-time differences on the evaluation grid](../results/stage24_25/24_threshold.png)

[Vector PDF](../results/stage24_25/24_threshold.pdf). In the lower panels each point subtracts the named comparator from B5-R. A negative risk difference favors B5-R. Positive values on the right indicate more time with one channel excluded.

### Delivery and cost on the 21 evaluation links

Each [policy summary](../results/stage24_25/summary.csv) uses 21 links × 32 one-minute histories, giving **4,032,000 offered payloads**, **80,640 assessments** and **79,968 complete windows**. Risk is the mean conditional probability of missing the receiver deadline on held interference paths, scaled to one million payloads. The integer column counts sampled failures. A payload that reached the receiver but lacks confirmation is a delivery.

| Policy | Internal target per million | Expected risk [95% interval] | Sampled misses | Time on 36 (%) | Changes/min | Fallbacks/min | Guard holds/min |
|---|---:|---:|---:|---:|---:|---:|---:|
| B2-A | 100 | 13.670 [11.191, 16.148] | 57 | 46.2495 | 48.692 | 0.853 | 21.076 |
| B2-M | 40 | 9.155 [7.032, 11.279] | 37 | 50.3251 | 51.955 | 1.065 | 22.418 |
| B2-U | 41 | 9.229 [7.100, 11.359] | 37 | 50.1753 | 51.725 | 1.039 | 22.501 |
| B5-R | 100 | 8.503 [6.433, 10.573] | 35 | 50.3228 | 52.064 | 1.054 | 22.371 |

| Policy | Fallbacks / guard holds | Common model risk per million | Common windows passing | False pass (%) | Held exceedance (%) | Expected DATA / 1,000 | Expected duplicates / 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B2-A | 573 / 14,163 | 13.360 | 77,191 (96.527%) | 2.761 | 0.596 | 1,174.185 | 37.621 |
| B2-M | 716 / 15,065 | 8.856 | 78,868 (98.624%) | 0.529 | 0.419 | 1,173.123 | 37.566 |
| B2-U | 698 / 15,121 | 8.924 | 78,863 (98.618%) | 0.535 | 0.440 | 1,173.186 | 37.568 |
| B5-R | 708 / 15,033 | 8.072 | 79,264 (99.120%) | 0.000 | 0.454 | 1,173.416 | 37.622 |

The common model scores the chosen schedules under the generating law. False passes are windows that passed the internal test but failed the common one, divided by all complete windows. Held exceedances use realized exposure and conditional probabilities. Nominal B5-R uses the same risk law as the common screen, so zero false passes are expected by construction. Its window pass rate can be higher while its held exceedance rate is also slightly higher than B2-M's. Each fallback selects the lowest modeled risk available after all maps fail the internal test. The guard can delay restoration to 37 channels. These counts do not measure energy.

**Held balance.** Both intended matches met their predeclared tolerances. For B5-R minus B2-M the time difference was −0.00236 percentage points [−0.13314, +0.12843] within ±1 point, and changes differed by +0.109/min. For B5-R minus B2-U the change difference was +0.339/min [+0.175, +0.503] within ±1/min, and time differed by +0.147 points. B2-A differed by +4.073 points and +3.372 changes/min in the same subtraction order, outside both margins. Matching averages still allows different maps, timing and overhead.

### Paired comparison and influence

Let $r_{gjp}$ denote the [session](../results/stage24_25/sessions.csv) risk per million at link $g$, history $j$, policy $p$. For each comparison with $c$, the [analysis](../scripts/stage24_25/report.py) computes

$$
d_j=\frac{1}{21}\sum_{g=1}^{21}(r_{gj,\mathrm{B5\text{-}R}}-r_{gj,c}),\qquad
\bar d\ \pm\ t_{0.975,31}\frac{s_d}{\sqrt{32}}.
$$

For example, history 0 starts with a difference of $0.919338276-1.843262571=-0.923924295$ per million on identifier 1, phase 1. The 21 differences sum to +51.614161, so [history 0](../results/stage24_25/blocks.csv) contributes **+2.457817** per million. All 32 history means receive equal weight.

| B5-R minus | Mean difference [pointwise 95% interval] | Links lower / tied / higher | Histories lower / tied / higher |
|---|---:|---:|---:|
| B2-A | −5.166 [−6.324, −4.008] | 17 / 0 / 4 | 31 / 0 / 1 |
| **B2-M, primary** | **−0.652 [−1.498, +0.194]** | **13 / 0 / 8** | **19 / 0 / 13** |
| B2-U | −0.726 [−1.570, +0.118] | 13 / 0 / 8 | 19 / 0 / 13 |

The nominal gap shrank by $1-0.652046/5.166353=87.4\%$ relative to the original B2-A comparison **in this run**. This is a descriptive ratio. It cannot assign that fraction of the effect to a single mechanism. The two matched intervals include zero, leaving both a residual benefit and a small disadvantage plausible. Equivalence has not been established.

The [link differences](../results/stage24_25/cells.csv) ranged from −5.921 (0x7C62, phase 3) to **+2.389** (0x24F9, phase 3), with median −0.00255. On the adverse link B2-M averaged 7.093 and B5-R 9.482, with a pointwise interval for the difference of [−3.920, +8.697]. History 1 contributed a particularly large +79.699 on that link. Dropping one history at a time across the whole grid left means from −0.800 to −0.465. All histories, including 1, remain in the reported estimate.

## Stage 25 · Which assumptions reverse the result?

![Risk differences and exclusion-time gaps for nominal operation and all nine sensitivity cases](../results/stage24_25/25_mismatch.png)

[Vector PDF](../results/stage24_25/25_mismatch.pdf) · [All 21 paired comparisons](../results/stage24_25/paired.csv). B2-M remains fixed at 0.40. The first five cases change the assumed model while retaining nominal simulated conditions. The last four change the physical process or observations. All risks and differences below are expected misses per million. Both differences use B5-R minus B2-M. Δ36 is the difference in time with a channel excluded in percentage points. The two-sided Holm adjustment covers the nine secondary tests together. The plotted and tabulated 95% intervals are pointwise.

| Condition | B2-A | B2-M | B5-R | Difference [95% interval] | Holm p | Δ36 | Links lower / tied / higher |
|---|---:|---:|---:|---:|---:|---:|---:|
| Assume 5% busy, true 10% | 137.460 | 18.942 | 12.893 | −6.049 [−8.570, −3.528] | 0.000233 | +1.660 | 19 / 0 / 2 |
| Assume 15% busy, true 10% | 9.651 | 7.917 | 8.139 | +0.222 [−0.751, +1.195] | 1.000 | −1.012 | 9 / 0 / 12 |
| Assume 1 ms, true 2 ms | 12.869 | 8.064 | 9.503 | +1.439 [+0.557, +2.321] | 0.0159 | −1.879 | 9 / 0 / 12 |
| Assume 4 ms, true 2 ms | 14.121 | 9.607 | 7.963 | −1.644 [−2.771, −0.518] | 0.0336 | +0.885 | 14 / 0 / 7 |
| Reflection phase error +15° | 170.113 | 122.591 | 154.697 | +32.106 [+25.869, +38.343] | 8.92 × 10⁻¹¹ | −2.247 | 6 / 0 / 15 |
| S2, current observation | 56.231 | 53.669 | 54.701 | +1.032 [+0.138, +1.926] | 0.119 | −0.442 | 6 / 0 / 15 |
| S2, observation 500 ms old | 122.744 | 119.783 | 121.648 | +1.865 [+0.266, +3.465] | 0.119 | −0.496 | 4 / 0 / 17 |
| Erlang-2 ON, exponential forecast | 9.847 | 6.072 | 5.238 | −0.834 [−1.853, +0.184] | 0.315 | −0.002 | 14 / 0 / 7 |
| Known 25% external load | 25.171 | 23.902 | 24.389 | +0.486 [−1.077, +2.049] | 1.000 | −0.986 | 8 / 0 / 13 |

**Four comparisons survive Holm adjustment at 5%.** B5-R had lower risk when occupancy was underestimated or persistence was overestimated. It had higher risk when persistence was underestimated or the reflected phase was misestimated. The phase error increased B5-R risk relative to B2-M in all 32 history means. The largest adverse link in that case was 0x24C5, phase 2 (+82.948). B5-R also spent less time excluding a channel in both adverse cases and more in both favorable cases. Exclusion time was matched only under nominal conditions.

**Observation age.** When the same S2 process was observed 500 ms late, mean risk rose from 53.669 to 119.783 for B2-M and from 54.701 to 121.648 for B5-R. Both also waited 50 ms for activation. The extra risk with stale information is a descriptive within-policy comparison. The two between-policy intervals exclude zero pointwise, but neither passes the nine-test adjustment.

**Remaining uncertainty.** Overestimating occupancy, changing the busy-duration shape and accurately modeling a 25% load yielded inconclusive differences. The Erlang-2 case had 25 sampled B2-M misses and 26 B5-R misses even though expected risk was lower for B5-R. Under phase error the corresponding counts were 496 and 622. Each count uses 4,032,000 payloads. All sampled totals are in [summary.csv](../results/stage24_25/summary.csv).

## Scope of the evidence

The original comparison with B2-A remains useful. Its magnitude on this fixed grid depends strongly on the threshold chosen for that comparator. A separate nominal advantage over a similarly conservative independence model remains unresolved. The sensitivity results support conditional conclusions about the assumed interference and propagation model. They cannot isolate correlation alone or establish general superiority, optimality outside the 38 maps, performance on unseen devices, battery savings or audible quality. The study reused the Stage 23 link grid with fresh histories. It leaves the historical RF and LC3 results unchanged.
