# Paper 01 | V4 research companion

**Correlation-Aware Adaptive Frequency Hopping for Deadline-Constrained Bluetooth LE Audio**

This directory is the reproducibility companion for the separate V4 manuscript (unpublished working paper, December 30, 2026). It preserves the trajectory-dependent shared-payload GFSK model and restores static, adaptive, stress, feedback, multi-event and native LC3 analyses using the corrected receiver model. Earlier V2 and V3 scientific versions are preserved.

## Start here

**V4 implementation review** · [Corrections and verification results](V4_CORRECTIONS.md) · [Rebuild the comparison](REPRODUCIBILITY.md#4-rebuild-the-review-comparison)

The controlled rerun retained the 23.74% primary reduction. The original and corrected implementations produced identical primary and adaptive schedules on the same machine. The [verification report](V4_CORRECTIONS.md) details a small historical cost discrepancy at 0.25 ms, the inclusive gate count and the newly released paired delay evidence. This branch changes companion code and documentation only.

| What you want to do | Where to go |
|---|---|
| Find a manuscript figure, table, result or implementation | [Paper-to-evidence index](PAPER_MAP.md) |
| Verify the public scientific snapshot or regenerate public plots | [Reproduction guide](REPRODUCIBILITY.md#1-public-only-quick-start) |
| Re-run numerical diagnostics from frozen inputs | [Full-evidence guide](REPRODUCIBILITY.md#2-authorized-full-evidence-replay) |
| Check this review branch | [Review checksums](PUBLIC_SHA256SUMS), [numerical verifier](verify_v4.py) |
| Inspect the original scientific evidence inventory | [Original manifest](MANIFEST.json), [original public checksums](frozen/PUBLIC_SHA256SUMS), [original full checksums](SHA256SUMS) |
| Understand the earlier primary-experiment code | [Preserved V3 workflow](../Paper_01_AFH_V3/README.md) |

## Match to the V4 paper

The primary controlled synthetic comparison at an interference correlation time of 8 ms uses a fixed held receiver bank and comparable channel-exclusion time: B2-M (shared-payload RF-reset baseline) gives 14.4192 expected deadline misses per million offered payloads and B5-R (correlation-aware) gives 10.9962, a relative reduction of 23.74% (see [primary replay results](trajectory_step3/replay/summary_all_taus.csv) and [Figure 4](reconciliation/figures/Fig_Step3_Matched_AFH_Replay.pdf)).

The separate predeclared mean-risk validation observes one miss in 64,000 independent waveform trials; its one-sided 95% upper bound is 74.12 per million (see [direct trial record](trajectory_step4/direct/direct_primary_result.json)). This is a stationary frozen-schedule mean test, not a guarantee for every window. Secondary scenario comparisons can have different costs and may yield adverse or inconclusive outcomes. Lower mean loss or pair-start risk does not imply lower conditional clustering. The audio experiment quantifies normalized PCM distortion relative to the loss-free native decoder output, not perceptual QoE or listening quality.

**Release identity:** reviewed V4 manuscript PDF SHA-256 `b2904a4e44c718eeb65716ae40e580fde67af92a7751ed03796e03a5f74864a5`. The PDF and Overleaf source are provided separately to authorized collaborators. All nine manuscript figures match the repository-linked visual content (seven byte-identical, two differing only in PDF creation timestamps). The scientific Git snapshot is [5118c42098c0196b3f29d26223f55e6fc0dbb7c2](https://github.com/majid-moradikia/Wireless_Research/commit/5118c42098c0196b3f29d26223f55e6fc0dbb7c2); navigation updates do not alter its results.

## Directory guide

- [`trajectory_step1`](trajectory_step1/) and [`trajectory_step2`](trajectory_step2/): trajectory-gated forward waveform receiver and chronological failure kernels.
- [`trajectory_step3`](trajectory_step3/) and [`trajectory_step4`](trajectory_step4/): frozen primary replay and independent calibration/direct-test compact outputs.
- [`reconciliation/figures`](reconciliation/figures/): saved primary manuscript result figures.
- [`v4_recovery/evaluation`](v4_recovery/evaluation/): full-counter static diagnostics, adaptive scenario evaluation, stress cases, parameter grids, Erlang activity, and figures.
- [`v4_recovery/bidirectional`](v4_recovery/bidirectional/): synthetic response waveform and joint marked delivery/confirmation/duplicate kernels.
- [`v4_recovery/math`](v4_recovery/math/) and [`vid_stage/simulation`](vid_stage/simulation/): reliability algebra, fixed-session loss counts, run/pair risk and independent checks.
- [`v4_recovery/audio`](v4_recovery/audio/): loss probabilities and saved native LC3 concealment-distortion results.
- [`v4_recovery/qa`](v4_recovery/qa/): independent numerical audit inputs and logs.
- [`review_gate`](review_gate/): frozen inherited source/configuration dependencies. Some files implement the earlier scalar model and are **not** V4 execution entry points.

## Availability and scope

The [original snapshot](https://github.com/majid-moradikia/Wireless_Research/tree/0b42b3ca22c29a618e0f3f06044e8f4a3e8d04ee/Paper_01_AFH_V4) contains 137 checksummed scientific files. Its full evidence inventory has another 37 larger artifacts. The review includes new checks and compact supplements. It preserves all original result tables, figures and numerical summaries. See the [reproduction guide](REPRODUCIBILITY.md) for public rebuilds, authorized frozen evidence and the native audio prerequisites.

Historical release refs at the time V4 was frozen: [main](https://github.com/majid-moradikia/Wireless_Research/commit/98f59edc59f8082eecccb4f7e746720cd06222a6), [V2](https://github.com/majid-moradikia/Wireless_Research/commit/2a077f7df5e44ce937a3b3aa9c0ed99977875d70), [V3](https://github.com/majid-moradikia/Wireless_Research/commit/6effc674469693168678ea5ae83edc0a3009aea5). No earlier scientific artifacts are overwritten.
