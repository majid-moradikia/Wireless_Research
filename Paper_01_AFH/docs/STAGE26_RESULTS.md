# Stage 26 · What remains after matching exclusion time?

[Design](STAGE26.md) · [Verification](STAGE26_VALIDATION.md) · [Notebook 09](../notebooks/09_Matched_Persistence.ipynb) · [All tables](../results/stage26/) · [Vector figure](../results/stage26/26_matched_persistence.pdf)

**At 8 ms, B5-R reduced mean conditional deadline risk by 2.566 expected misses per million relative to B2-M** (19.57% of the B2-M rate). The policies spent 51.006% and 50.984% of the time on 36 channels, respectively. Six of 21 links favored B2-M. At 0.25 ms and in the existing 2 ms data, the intervals include zero. Neither comparison establishes equivalence.

![All policy rates, paired differences with pointwise intervals and exclusion-time balance](../results/stage26/26_matched_persistence.png)

## Matched comparison

All rates and differences below are conditional expected receiver deadline misses per million offered payloads. Differences subtract the comparator from B5-R. Negative values favor B5-R. Each interval is a pointwise two-sided 95% Student interval over 32 paired histories after averaging the 21 links within each history.

| External persistence | B2-M factor | B2-M | B5-R | Difference [95% CI] | Reduction | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.25 ms · new, exploratory | 1.00 | 6.868 | 6.835 | −0.033 [−0.099, +0.034] | 0.48% | 0.32387 | 0.32387 |
| 2 ms · Stage 24 | 0.40 | 9.155 | 8.503 | −0.652 [−1.498, +0.194] | 7.12% | 0.12596 | — |
| **8 ms · new, primary** | **0.29** | **13.115** | **10.549** | **−2.566 [−4.138, −0.994]** | **19.57%** | **0.00225** | **0.00451** |

The Holm adjustment covers the two new matched comparisons. The 2 ms point reuses Stage 24 and contributes no new independent evidence. All reductions are ratios of means. The 0.25 ms and 2 ms reductions are uncertain estimates.

The paired **8 ms minus 0.25 ms** change in the B5-R minus B2-M contrast was **−2.534 [−4.108, −0.960]**. We subtracted within each shared history before computing this descriptive interval. The matched advantage was larger with persistent Wi-Fi in these simulations. The correctly specified external law changes both marginal error probabilities and temporal dependence. Calibration also changes the B2-M threshold. This comparison cannot isolate a pure correlation effect or establish a trend between the tested settings.

## Did calibration transfer to held links?

The [schedule-only search](../results/stage26/calibration.csv) used separate identifiers and starts. We [froze](../results/stage26/frozen_factors.json) the factors before held replay. The match criterion concerns the **mean time with one channel excluded**. The allowed absolute difference is one percentage point (pp). Update rates are separate costs.

| ms | Calibration B5-R target | Held B2-M | Held B5-R | Gap, pp | Match | Change in updates/min |
|---:|---:|---:|---:|---:|---|---:|
| 0.25 | 49.9818% | 49.6695% | 49.6720% | +0.002480 | Pass | +0.00595 |
| 2 | 50.5335% | 50.3251% | 50.3228% | −0.002356 | Pass | +0.10863 |
| 8 | 51.1874% | 50.9844% | 51.0064% | +0.022073 | Pass | −0.04464 |

At 8 ms, the paired interval for the mean exclusion-time gap was [−0.166, +0.210] pp. The policies can still choose different maps or change them at different times. Per 1,000 payloads, B5-R used **0.544 more expected DATA attempts** and **0.097 more expected duplicates** than B2-M. B5-R also used slightly more of both at 2 ms. At 0.25 ms its duplicate rate was marginally higher. Exclusion-time balance does not imply energy balance.

## Comparison with the original independence threshold

B2-A keeps its threshold fixed. At 8 ms B5-R spent about 4.95 pp more time excluding one channel than B2-A. Matching narrows the mean difference from 11.600 to 2.566 per million. The nominal 2 ms comparison also narrows substantially and its matched interval crosses zero. At 0.25 ms, B2-M and B2-A have identical active schedules because calibration selected 1.00.

| ms | B2-A | B5-R minus B2-A [95% CI] | Reduction | Raw p | Links lower / tied / higher | Histories lower / tied / higher |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 6.868 | −0.033 [−0.099, +0.034] | 0.48% | 0.32387 | 7 / 11 / 3 | 11 / 18 / 3 |
| 2 | 13.670 | −5.166 [−6.324, −4.008] | 37.79% | 2.90 × 10⁻¹⁰ | 17 / 0 / 4 | 31 / 0 / 1 |
| 8 | 22.149 | −11.600 [−13.720, −9.479] | 52.37% | 2.21 × 10⁻¹² | 19 / 0 / 2 | 32 / 0 / 0 |

These are descriptive comparisons on the same Stage 26 paths within each setting. The paired long-minus-short difference against B2-A was −11.567 [−13.688, −9.447]. Stage 23 used a different replay seed. Its delivery means do not enter these differences.

## Where B5-R did worse

| ms | Matched links lower / tied / higher | Histories lower / tied / higher | Largest increase vs B2-M | Identifier, phase |
|---:|---:|---:|---:|---|
| 0.25 | 7 / 11 / 3 | 11 / 18 / 3 | +0.000160 | 36D2, 3 |
| 2 | 13 / 0 / 8 | 19 / 0 / 13 | +2.389 | 24F9, 3 |
| 8 | 15 / 0 / 6 | 21 / 0 / 11 | +5.089 | 7C62, 2 |

- **8 ms.** At identifier 7C62, phase 2, risk rose from 21.235 to 26.323 per million. The link-specific pointwise interval for the increase was wide [−5.306, +15.483]. The same identifier at phase 3 had the largest decrease, −20.318. The median link difference was only −0.206. Removing one history at a time left the overall mean between −2.743 and −2.122. All 32 histories remain in the estimate.
- **2 ms.** Eight links had higher means for B5-R. For the largest increase, the interval was [−3.920, +8.697]. The median matched difference was −0.00255.
- **0.25 ms.** Eleven links tied, and all policies recorded 30 sampled misses. Omitting history 4 would leave a mean difference of only −0.000081. The largest adverse difference had interval [−0.000166, +0.000485]. All three positive differences are retained below.

These are descriptive link checks. Selecting extremes after observing outcomes can exaggerate their apparent size. The [history table](../results/stage26/blocks.csv), [link table](../results/stage26/per_link.csv) and [paired statistics](../results/stage26/paired.csv) preserve signs and full precision. The table gives B5-R minus B2-M (M) and B5-R minus B2-A (A) in expected misses per million. Phase is the number of quarter turns relative to 0.8 radians.

| UID · hex | Phase | M 0.25 ms | M 2 ms | M 8 ms | A 0.25 ms | A 2 ms | A 8 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · 8E46 | 1 | 0 | -0.32668 | +1.1746 | 0 | -6.7757 | -12.431 |
| 1 · 8E46 | 2 | 0 | -0.0022471 | -0.010819 | 0 | -0.0022471 | -0.010819 |
| 1 · 8E46 | 3 | -0.68371 | +1.8081 | +4.7221 | -0.68371 | -0.54774 | +0.52188 |
| 2 · 2AA6 | 1 | 0 | -3.017 | +4.3112 | 0 | -17.2 | -23.577 |
| 2 · 2AA6 | 2 | -0.00072256 | -0.0025499 | -0.0025264 | -0.00072256 | -0.0025499 | -0.0025264 |
| 2 · 2AA6 | 3 | -0.00027868 | +1.3179 | -12.171 | -0.00027868 | -0.040519 | -19.003 |
| 3 · 24F9 | 1 | 0 | -0.034376 | -0.2368 | 0 | -8.5911 | -21.269 |
| 3 · 24F9 | 2 | -1.8326e-06 | +1.8534 | -6.2616 | -1.8326e-06 | +1.8534 | -6.2616 |
| 3 · 24F9 | 3 | 0 | +2.3887 | -4.949 | 0 | +0.95798 | -12.81 |
| 4 · B6D4 | 1 | 0 | +0.056613 | -7.9541 | 0 | -16.086 | -29.896 |
| 4 · B6D4 | 2 | -1.7088e-08 | +0.0017241 | -0.0033006 | -1.7088e-08 | +0.0017241 | -0.0033006 |
| 4 · B6D4 | 3 | 0 | -2.3398 | -7.9109 | 0 | -4.509 | -12.46 |
| 5 · 7C62 | 1 | 0 | +1.4691 | +0.72716 | 0 | -13.371 | -33.45 |
| 5 · 7C62 | 2 | +7.8062e-09 | +0.0018415 | +5.0886 | +7.8062e-09 | +0.0018415 | +5.0886 |
| 5 · 7C62 | 3 | +1.2976e-06 | -5.9213 | -20.318 | +1.2976e-06 | -7.8751 | -24.02 |
| 6 · 36D2 | 1 | 0 | -0.25101 | -0.20638 | 0 | -7.1204 | -22.301 |
| 6 · 36D2 | 2 | 0 | -0.00027911 | -5.2128 | 0 | -0.00027911 | -5.2128 |
| 6 · 36D2 | 3 | +0.00015964 | -4.2141 | -2.3647 | +0.00015964 | -8.1222 | -6.6576 |
| 7 · 24C5 | 1 | -0.00044928 | -5.0779 | +0.65543 | -0.00044928 | -18.572 | -11.796 |
| 7 · 24C5 | 2 | 0 | -0.0076607 | -0.01638 | 0 | -0.0076607 | -0.01638 |
| 7 · 24C5 | 3 | -0.00031692 | -1.3953 | -2.9533 | -0.00031692 | -2.4839 | -8.0298 |

## Expected and sampled delivery

Each row covers 4,032,000 offered payloads. Expected counts use unrounded replay risk. Sampled counts use common packet draws and can differ from the expectations. The model column gives modeled risk per million. Pass is the percentage of 79,968 complete windows meeting the common modeled target. The final two columns are sampled totals. Their difference is the sampled receiver miss count.

| ms | Policy | Replay / million | Expected misses | Sampled misses | Model / million | Pass % | Unconfirmed | Received but unconfirmed |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | B2-A | 6.868 | 27.690 | 30 | 6.264 | 99.135 | 2016 | 1986 |
| 0.25 | B2-M | 6.868 | 27.690 | 30 | 6.264 | 99.135 | 2016 | 1986 |
| 0.25 | B5-R | 6.835 | 27.558 | 30 | 6.257 | 99.142 | 2016 | 1986 |
| 2.0 | B2-A | 13.670 | 55.116 | 57 | 13.360 | 96.527 | 1646 | 1589 |
| 2.0 | B2-M | 9.155 | 36.914 | 37 | 8.856 | 98.624 | 1594 | 1557 |
| 2.0 | B5-R | 8.503 | 34.285 | 35 | 8.072 | 99.120 | 1589 | 1554 |
| 8.0 | B2-A | 22.149 | 89.305 | 92 | 21.713 | 95.846 | 1850 | 1758 |
| 8.0 | B2-M | 13.115 | 52.882 | 56 | 13.343 | 98.288 | 1767 | 1711 |
| 8.0 | B5-R | 10.549 | 42.534 | 42 | 11.115 | 99.066 | 1753 | 1711 |

## Operating costs

Changes, fallbacks and restoration guard holds are means per minute. DATA attempts and duplicates are expectations per 1,000 offered payloads. [Summary CSV](../results/stage26/summary.csv) includes sampled transmission measures, expected unconfirmed counts, model diagnostics and absolute intervals.

| ms | Policy | Time K=36, % | Mean K | Changes | Fallbacks | Holds | DATA | Duplicates |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | B2-A | 49.6695 | 36.50330 | 51.5967 | 1.0268 | 22.2396 | 1218.10316 | 53.70933 |
| 0.25 | B2-M | 49.6695 | 36.50330 | 51.5967 | 1.0268 | 22.2396 | 1218.10316 | 53.70933 |
| 0.25 | B5-R | 49.6720 | 36.50328 | 51.6027 | 1.0268 | 22.2336 | 1218.10043 | 53.70979 |
| 2.0 | B2-A | 46.2495 | 36.53750 | 48.6920 | 0.8527 | 21.0759 | 1174.18475 | 37.62068 |
| 2.0 | B2-M | 50.3251 | 36.49675 | 51.9554 | 1.0655 | 22.4182 | 1173.12256 | 37.56588 |
| 2.0 | B5-R | 50.3228 | 36.49677 | 52.0640 | 1.0536 | 22.3705 | 1173.41634 | 37.62249 |
| 8.0 | B2-A | 46.0563 | 36.53944 | 48.4836 | 0.8393 | 21.0253 | 1167.60369 | 34.64144 |
| 8.0 | B2-M | 50.9844 | 36.49016 | 52.6235 | 1.1562 | 22.4955 | 1166.34327 | 34.58890 |
| 8.0 | B5-R | 51.0064 | 36.48994 | 52.5789 | 1.1176 | 22.5134 | 1166.88700 | 34.68630 |

The study covers synthetic S0 traffic, a fixed link grid and the stated controller settings. The 8 ms finding concerns average receiver deadline risk under this design. It does not establish improvement for every link, device energy savings, audible improvement or performance under unknown interference laws.
