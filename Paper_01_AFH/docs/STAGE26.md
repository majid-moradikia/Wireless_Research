# Stage 26 · Matching channel exclusion time across Wi-Fi persistence

[Notebook 09](../notebooks/09_Matched_Persistence.ipynb) · [Results](STAGE26_RESULTS.md) · [Verification and commands](STAGE26_VALIDATION.md) · [Fixed protocol](../scripts/stage26/protocol.json) · [Tables](../results/stage26/)

[Stage 23](STAGE23_RESULTS.md) compared two controllers using the same risk threshold. B5-R often excluded one Bluetooth channel longer than B2-A. [Stage 24](STAGES24_25_RESULTS.md) compared B5-R with a stricter independence model at 2 ms. The residual difference was uncertain. Stage 26 asks whether this comparison changes with external Wi-Fi persistence, while matching the mean time on 36 channels separately at each persistence.

**Primary question.** At 8 ms, what is the paired difference in expected receiver deadline misses per million payloads for B5-R minus B2-M? Negative values favor B5-R. The 0.25 ms comparison is exploratory. The 2 ms point is existing Stage 24 evidence.

## Radio and chronological decisions

Both Wi-Fi sources are enabled throughout S0. Each is busy with probability 0.10 in stationarity. For external correlation time $\tau\in\{250,2000,8000\}$ µs, mean ON and OFF durations are $\tau/0.9$ and $\tau/0.1$. The collocated source retains 2 ms correlation time. External interference affects DATA and ACK. Collocated interference affects ACK at the phone. The selected $\tau$ governs both forecasts and physical replay. Neither controller faces an intentionally misspecified law.

The [adapter](../scripts/stage26/study26.py) calls the [existing kernel builder](../scripts/stage24_25/models.py) at every phase and persistence. It preserves the fixed GFSK error tables, two-path gain normalization, spectral coupling and 512 conditional paths per endpoint pair. It uses the original nominal bridge fixture and the existing external bridge seed 2001 for other persistence levels. The unchanged collocated process uses the original 2 ms law. The delivery kernel only needs the external source.

For four ordered CSA #2 hops $h_1,\ldots,h_4$, let $F_h$ be the external transition matrix weighted by DATA failure and $\pi$ the stationary row vector. The marginal probability is $q_h=\pi F_h\mathbf{1}$. The two controller scores for an event are

$$
r_{\mathrm{ind}}=\prod_{i=1}^{4}q_{h_i},\qquad
r_{\mathrm{corr}}=\pi F_{h_1} F_{h_2} F_{h_3} F_{h_4}\mathbf{1}.
$$

The [original scheduling code](../scripts/stage24_25/policy.py) scores the next 50 events from activation for each of 38 maps. The bank permits the full 37 channels or any one exclusion. Feasible maps are ranked by enabled count, risk and the fixed bank order. If none pass, the minimum-risk fallback is recorded. Decisions occur every 50 events and take effect five events later. Restoration uses two qualifying assessments at 80% of the internal threshold, with the existing urgent-change rule. Four 1 ms-spaced opportunities share a 4 ms deadline within each 10 ms event.

| Policy | Score | Internal threshold | Common evaluation threshold |
|---|---|---|---|
| B2-A | Independent | $\epsilon$ | $\epsilon$ |
| B2-M | Independent | $\lambda(\tau)\epsilon$ | $\epsilon$ |
| B5-R | Correlated | $\epsilon$ | $\epsilon$ |

Here $\epsilon=10^{-4}$. B2-M scales both feasibility and the restoration margin. No other controller parameter changes. The original B2-U comparison stays in Stage 24.

## Separate calibration and replay

1. For calibration, use identifiers 5392, 3073, 77CB, 3A46, F1A5, F756 and 95E9 (hexadecimal), each at offsets of one, two and three quarter turns from 0.8 radians. Start at $2048j+1024$, $j=0,\ldots,31$.
2. Sweep 100 threshold factors from 0.01 to 1.00 by 0.01. Match mean time on 36 channels to B5-R. Break ties by the smallest absolute difference in actual updates per minute and then the largest factor. Round both absolute cost gaps to 12 decimal places for comparison. Use schedules only. Verify the entire nominal cost curve against Stage 24.
3. Write and hash the [sweep](../results/stage26/calibration.csv) and [factors](../results/stage26/frozen_factors.json). The [runner](../scripts/stage26/run26.py) creates all held schedules and records their [digests](../results/stage26/schedule_lock.json) before drawing any held paths. It reuses the scheduling primitives directly to restrict the nominal policy set to three.
4. On the evaluation grid, use Stage 23 identifiers 1–7, the same phase offsets and starts $2048j$ modulo 65,536. The [traffic generator](../scripts/stage24_25/traffic.py) uses full seed 25012411 and the original indexed PCG64 streams. A given $j$ shares the collocated process and absolute-index packet uniforms across persistence settings. The external dwell times change. At each persistence, all links and policies share each history's paths and packet draws.
5. Generate fresh held outcomes at 0.25 and 8 ms. For 2 ms, recover the Stage 24 schedules and path fingerprints, then take all 35 original columns of the archived nominal rows for these three policies. No Stage 23 delivery outcomes enter the analysis. Its different master seed 23012027 makes those outcomes unsuitable for direct history pairing here.

Each policy and setting has 672 simulated minutes, 4,032,000 offered payload positions, 80,640 decisions and 79,968 complete windows. The first five and final 45 payloads contribute to session risk and exclusion time. They fall outside the 119 complete post-activation windows. A held match requires an absolute gap of at most one percentage point in mean time with one channel excluded. There is no post-evaluation adjustment.

## Quantities and uncertainty

Conditional risk per million is $10^6$ times the mean across all 6,000 payloads of the product of the four DATA failure probabilities conditional on realized overlaps. The receiver can have the payload without an ACK reaching the phone. Consequently, unconfirmed payloads comprise both misses and received-but-unconfirmed deliveries. Expected DATA attempts and duplicates use the original state recursion. Sampled counts use the shared packet uniforms.

The common-model pass rate is the fraction of complete windows with modeled risk at most $\epsilon$. It measures a model diagnostic. The primary delivery outcome uses conditional risk from held paths. Neither quantity guarantees delivery for every individual event.

The [report](../scripts/stage26/report26.py) reuses the Stage 24 paired estimator. For comparator $c$ and link $g$, subtract the two session risks per million and average within history first.

$$
d_j(\tau,c)=\frac{1}{21}\sum_{g=1}^{21}\left(R_{gj,\mathrm{B5\text{-}R}}(\tau)-R_{gj,c}(\tau)\right),
\qquad \bar d\ \pm\ t_{0.975,31}\,s_d/\sqrt{32}.
$$

All 95% intervals are pointwise. Two-sided p-values accompany the paired differences. Only the two new B2-M contrasts enter the Holm family. The descriptive long-minus-short interval uses $d_j(8000,c)-d_j(250,c)$ for the same $j$. Relative reduction is $-100\bar d/\bar R_c$. The 32 histories determine precision. The links, 6,048 policy sessions and individual payloads do not supply additional independent replicates.

## Reading the files

- [Plan](../results/stage26/plan.json), [replay lock](../results/stage26/replay_lock.json), [completion record](../results/stage26/completed.json) and [validation](../results/stage26/validation.json) pin the code, inputs, seeds, calibration and outputs.
- [Traffic](../results/stage26/traffic.csv) and [sessions](../results/stage26/sessions.csv) share hashes for both sources, exposure and packet draws. The inherited `case=nominal` denotes correct information in S0. Use `tau_us` for actual persistence and `source` for provenance.
- [Policy summaries](../results/stage26/summary.csv) give rates, expected counts, sampled totals and costs. `miss_total` is an integer count. `miss_count` in the summary is the mean sampled count per minute. `expected_misses` uses the conditional risk and offered denominator.
- [Balance](../results/stage26/matched_balance.csv), [paired estimates](../results/stage26/paired.csv), [links](../results/stage26/per_link.csv) and [history means](../results/stage26/blocks.csv) retain both favorable and adverse differences.
- [Long-minus-short estimates](../results/stage26/interaction.csv) and [paired differences by history](../results/stage26/interaction_blocks.csv) preserve pairing across persistence settings.
