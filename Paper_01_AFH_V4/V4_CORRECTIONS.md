# V4 implementation review and validation

**The primary result is unchanged.** With 8 ms external persistence the replay reproduced 14.41921842 expected deadline misses per million offered payloads for B2-M and 10.99619923 for B5-R. The relative reduction is **23.74%**. The fixed-history comparison has 12 configurations with lower risk, three ties and six with higher risk. The study does not establish superiority on every link.

The baseline is [0b42b3ca](https://github.com/majid-moradikia/Wireless_Research/tree/0b42b3ca22c29a618e0f3f06044e8f4a3e8d04ee/Paper_01_AFH_V4). The changes are confined to the V4 research companion. All original public numerical tables, result JSON files and PDFs remain byte-identical. The receiver, optimization, map decisions, thresholds, seeds, sampling plan and experimental design are unchanged.

## Primary evidence

Each setting uses 21 fixed configurations, 32 histories and 6,000 offered positions per policy. Negative differences favor B5-R. The crossed sensitivity calculation combines the two standard errors for the history and held-block axes in quadrature and uses the 97.5th percentile of the Student t distribution with 31 degrees of freedom.

| Persistence | B2-M, ppm | B5-R, ppm | Difference, ppm | Approximate crossed 95% interval, ppm |
|---|---:|---:|---:|---:|
| 8 ms | 14.419218 | 10.996199 | −3.423019 | [−5.110637, −1.735401] |
| 2 ms | 10.481657 | 8.748366 | −1.733291 | [−2.830450, −0.636133] |
| 0.25 ms | 10.914443 | 10.912842 | −0.001602 | [−0.003968, +0.000764] |

- At 8 ms the history-only interval is [−5.104856, −1.741182] ppm. The exclusion gap is +0.203993 percentage points. B5-R makes 0.400298 more changes per minute.
- The 2 ms comparison remains descriptive. At 0.25 ms the interval includes zero. Twenty configurations tie and one improves. Equivalence has not been established.
- The independent stationary mean test reproduced one miss in 64,000 newly regenerated waveform trials, 15.625 ppm observed and a one-sided exact 95% upper limit of 74.120715 ppm. This test concerns the frozen B5-R stationary mean. It does not test the comparative risk difference or certify each activation.
- The seven frozen calibration contrasts were checked arithmetically against their saved rates. Their relative reductions span 23.13–26.67%. The higher-resolution evaluation bank was regenerated. The three extra nested training campaigns were not repeated.

[Original rates](trajectory_step3/replay/summary_all_taus.csv) · [Paired contrasts](trajectory_step3/replay/paired_all_taus.csv) · [Both interval calculations](../Paper_01_AFH_V3/trajectory_step3/deliverables/figure_data.csv) · [Direct test](trajectory_step4/direct/direct_primary_result.json)

### Historical cost discrepancy at 0.25 ms

All nine primary rates and all six risk contrasts agreed exactly after parsing the CSVs. The Windows replay produced the following small operating-cost difference from the archive.

| Quantity at 0.25 ms | Frozen archive | Windows, both code versions |
|---|---:|---:|
| B5-R fraction with 36 channels | 0.511903522 | 0.511891121 |
| B5-R mean guard holds per session | 21.556548 | 21.555060 |
| B5-R minus B2-M exclusion gap, percentage points | 0.003720 | 0.002480 |

The aggregate difference corresponds to one guard hold and 50 positions among 4,032,000. Both gaps are within the one-percentage-point tolerance. The historical cause is unresolved. Public aggregate data do not localize the changed decision. We preserved the archive and the selection rule.

To isolate the effect of the edits, the untouched driver and original V4 sources were run on the same machine with the same regenerated banks. Six files at each of three settings matched byte for byte between original and corrected runs. These include schedules, all 6,048 session rows, summaries, contrasts, per-link results and history-by-block contrasts. The adaptive schedules, traffic strata, gate labels, factors and contrasts also matched byte for byte. Every legacy field of the adaptive session and summary tables matched between these runs. This isolates the review changes from the difference with the historical environment.

## What changed

1. **Activation timing.** The archived `lag_gate_total` covers events `n` through `n+4` and records 180 changes. The new `lag_gate_total_through_activation` checks all five transitions through `n+5`. It counts an assessment once when any transition occurs. Both switched scenarios separately yield **210 of 3,840** assessments (5.46875%). The 30 additional cases occur in history 2 with shift 72. The diagnostic follows schedule selection and cannot affect it. Qualifying restores, physical returns to the full map and sessions ending reduced now have distinct fields.
2. **Paired delay evidence.** The [32 signed pairs](v4_recovery/evaluation/activation_v1/observation_delay_pairs.csv) come from the corrected Windows session replay. For each history subtract the current-observation B5-R risk from the 500 ms delayed risk. Their mean is +12.027651 ppm, with standard error 3.232865 ppm and history-only 95% interval **[5.434180, 18.621123]**. The interval uses the sample standard deviation of the paired differences divided by √32 and a t multiplier with 31 degrees of freedom. The [report](v4_recovery/evaluation/activation_v1/activation_diagnostics.json) binds the original public summary and the regenerated session table. Only the compact pairs are included. The checker validates the session digest format alone when the full table is unavailable.
3. **Static protocol.** The [original protocol](v4_recovery/evaluation/protocol_original.json) remains byte-identical. The [clarification](v4_recovery/evaluation/protocol.json) explicitly records its post-results status. Figure 6(a) displays B0, B1, B2, B3, B2-K36 and B3-K36. Panel (b) also includes B1-K36 in the union, as the executable selector always did. Thirty unique pairs come from that fixed marginal choice. The 97-pair RF-reset and ordered mean absolute errors remain 12.962253 and 8.485677 ppm. Coverage uses all 65,536 starts. Summaries of held risk use available selections.
4. **Feedback.** The [original direct summary](v4_recovery/bidirectional/direct_joint_summary.json) remains intact. [Version 2](v4_recovery/bidirectional/direct_joint_summary_v2.json) retains all 216 point estimates and all 108 binary Clopper–Pearson intervals. All 108 binary model values lie inside their marginal intervals. For bounded counts, 44 zero-width normal intervals prompted a separate reporting correction. All count intervals now use a two-sided empirical Bernstein bound with physical clipping. For range width `R`, sample size `n` and sample standard error `s`, the half-width is `sqrt(2 log(80)) s + 7 R log(80) / (3 (n−1))`. The two tails each receive 0.025. These conservative intervals apply to direct trial means, with no simultaneous or model-bank coverage claim. Standardized descriptive discrepancies are null if either estimated standard error vanishes. No binary validation claim is extended to counts. The largest response-count discrepancy is 0.02723965.
5. **Audio provenance.** The decoder checks the original archive digest before reading packets, identifies the actual loaded library and records its digest without publishing local paths. Failure to verify the binary stops the run. All four loss-free PCM digests, 1,660 single/adjacent controls, four pattern summaries and 16 policy-by-clip distortion estimates were checked. All 16 estimates reproduced exactly. The Windows decoder binary differs from the historical Linux build. The audio, packets and binaries remain external.
6. **Rebuild checks.** The persistence validator rejects missing, duplicated or incorrect grids, including inconsistent aliases. The sparse replay publishes a validated session file with an atomic replacement in the disposable run directory, including on Windows.

## Verification record

The [rebuild instructions](REPRODUCIBILITY.md#4-rebuild-the-review-comparison) use separate output directories. The run used x64 Windows, Python 3.12.10, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8 and Zig 0.13.0 with fast math and floating-point contraction disabled. The archived and regenerated files have distinct provenance. Different compression metadata and floating-point implementations can yield different hashes. Only comparisons explicitly described as byte-identical used raw equality.

| Check | Result |
|---|---|
| [Public regression tests](tests/) | 25 tests passed, covering malformed protocols, activation timing, pairing, archive and decoder provenance, and feedback intervals |
| Forward and reverse waveform checks | 15,600 projection decisions, 720 full-waveform decisions and 2,304 reverse checks passed |
| Restored receiver and static replay | 12 bank records, 56 static rows and 97 unique same-map pairs passed |
| Adaptive, robust grid and Erlang checks | 77 risk means, 66 contrasts, 100 factor rows, nine grid cases and 224 Erlang session rows checked |
| Sparse and feedback replay | 63 link-policy rows, 8,192 frozen positions and 36 direct conditions with 2,048 trials each checked |
| Regenerated figures | Figures 4 and 6–9 matched the frozen renderings pixel for pixel at 150 dpi |
| Public evidence | 130 of 137 baseline files stayed at their original paths with identical hashes. Six source files and the active protocol changed. The original protocol is retained separately. |

The adverse and inconclusive stress cases remain in the [contrast table](v4_recovery/evaluation/adaptive_contrasts.csv). In particular, assumed occupancy 0.15 gives approximately **+1.389 ppm** for B5-R versus B2-M, with unequal costs. The observations concern the specified synthetic receiver and schedules. They do not establish hardware or perceptual performance.
