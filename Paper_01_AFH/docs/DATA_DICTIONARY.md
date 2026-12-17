# Data dictionary

Start with the [input inventory](../data/sources.csv), [data preparation and provenance](../data/README.md) and [model equations](MODEL_AND_NOTATION.md). Paths here are relative to the paper directory. For each CSV in [results/reference/tables](../results/reference/tables/) the filename below omits the extension. Counts exclude the header. Historical ZIP members use paths recorded in the [source map](../results/reference/manifests/source_map.csv). See [private artifacts](ARTIFACTS.md) for the complete evidence.

## 1. Indexing, units and keys

CSV files have a header and comma separators. Preserve full floating-point precision on input. A blank or `NA` normally means undefined, unavailable or inapplicable. Empty `lost` in an audio example denotes a valid zero-loss mask. Signed infinities in power and interval bounds have specific meanings below. Do not convert absent results to zero.

| Field or family | Definition |
|---|---|
| `scenario`, `regime` | Source gate, encoded 0 quiet, 1 external_only, 2 local_only, 3 combined. This is an enabled effect. Actual overlap can be zero in any regime. |
| `profile` | S0 continuous combined, S1 slow switching or S2 fast switching. The [schedule definition](../src/afh/controller.py) uses the absolute event number. |
| `j`, `c0` | Chronological base history 0–31, initial counter `2048*j`. In static work `c0` is the start of the tested circular window. |
| `n`, `counter`, `H` | Absolute zero-based event, 16-bit wrapped counter and horizon in events. One event is 10 ms. In aggregate tables `n` denotes sample count. |
| `channel`, `K`, `map_id` | Channel 0–36, number enabled and m followed by ten hex digits. Bit k enables channel k. Keep the m prefix. |
| `map_index`, `active`, `raw`, `chosen`, `applied` | Integers indexing `20B_bank`. Index 0 enables all 37. An index m from 1 to 37 omits channel 37−m. An unavailable choice is −1. In `excluded`, −1 means no omission. |
| `model`, `own_model` | Independent or Markov subevent forecast. `own` uses the decision maker's model. `ref` and `common` refer to the shared Markov evaluation. |
| `risk`, `received_unconfirmed`, `unconfirmed` | Receiver miss probability, probability of delivery without positive confirmation, and their sum. `confirmed` in an expectation is one minus `unconfirmed`. Realized flags have Boolean type. |
| `data`, `dup`, `response`, `retries` | Mean DATA attempts, duplicate attempts, replies sent and DATA attempts after the first per offered payload. A duplicate begins after a previous successful delivery. |
| `held`, `empirical_risk`, `miss_count` | Held risk integrates packet randomness on a frozen RF path. The empirical rate and count use sampled receiver misses. `actual_` refers to realized quantities. Check the denominator in each table. |
| `left`, `right`, `comparison`, `delta_` | Ordered comparison. Differences use left minus right. `lower/equal/higher` count signed outcomes. A positive relative reduction uses one minus the ratio of means. |
| `_sd`, `_min`, `_q25`, `_median`, `_q75`, `_max` | Sample standard deviation, extrema and quartiles over the stated units. `_lo/_hi` or `_low/_high` denote interval endpoints. Pointwise Student intervals may extend outside physical bounds. |
| `_us`, `_ms`, `_s`, `_mhz`, `_dbm`, `_db` | Microseconds, milliseconds, seconds, megahertz, absolute dBm, and dB ratios. Rates such as `changes_s` count changes per second. Probabilities and shares are fractions unless explicitly expressed as percentages. |

Use `(j, profile, policy)` for one dynamic session, adding `clip` for audio distortion. Pair policies on the other keys. Each profile shares paths with the other two. Static starts, episodes within a start, chronological sessions, audio blocks and frames identify different units. A join on `counter` alone can silently mix sessions or stages.

## 2. Inventories and inputs

| File | Contents |
|---|---|
| `data/sources.csv` | One input per row. `class` and `distribution` identify category and tracked or external storage. `version`, `source`, `source_url`, `terms` and `role` specify provenance and purpose. `bytes` and `sha256` identify the named file. `source_sha256` can identify an original recording before excerpt preparation. `rows` counts samples for PCM. `timing` describes the clock. |
| `results/reference/manifests/archives.csv` | Stage, complete ZIP filename, file SHA-256, ZIP member count and bytes. |
| `results/reference/manifests/source_map.csv` | Repository path `file`, stage, exact original `member`, uncompressed member digest, byte count and local file digest. Derived slices are described separately in `data/sources.csv`. |
| `results/reference/manifests/reference_checks.csv` | Stage, named metric, observed value, target and absolute tolerance `atol`. |
| `results/reference/manifests/kernel_checks.csv` | Scenario and model, number of ordered hop tuples, maximum event-level discrepancy, all-channel cycle mean and number of H50 starts above the threshold. |
| `configs/pilot.json` | Historical pilot parameters. The common link and timing fields also feed the later models. Use later policy banks, clocks and seeds only in their own stages. |
| `data/audio/sources.json` | Original recording, acquisition, channel and sample information, excerpt selection, gain and hash metadata. The [attribution guide](ATTRIBUTION.md) identifies changes and terms. |
| `data/audio/<clip>.wav` | Source PCM16 mono at 16,000 samples/s, 33,280 samples per clip. Keys are `speech_1272`, `speech_237`, `music_piano` and `music_band`. |
| External NIST gzip profiles | Relative start and duration in seconds on three independent clocks. See [WLAN fields and timing](../data/wifi/README.md). These supplementary inputs have no event-level join to the synthetic RF sessions. |

### Link data under `data/fixtures/`

`paper01_gfsk_per.csv` has 42 rows at 21 SINR values with two DATA lengths, 160 and 560 bits. Use 560 for this design. `paper01_gfsk_ack_per.csv` has 21 rows for 80-bit responses. The key is `(bit_block_length, sinr_db)`. Counts `packet_errors` and `bit_errors` come from `n_packets` simulated blocks. `per` is the observed block fraction in error. `ber` is bit error rate, and `per_iid_bit_approx` is the independent-bit approximation. `per_ci95_low/high` are the recorded binomial limits. The live lookup uses `per_jeffreys` for DATA and `per_jeffreys_monotone` for ACK. The upper envelope of the ACK interval is retained separately as `per_ci95_high_monotone`.

### Array conventions

Read NumPy files with `allow_pickle=False`. Shapes below list axes in order. Labels in each file control indexing. Probabilities, counts of expected events and weighted errors use float64. Realized counts per event and bit flags use uint8, and masks use Boolean values.

- `overlap` planes 0, 1, 2 are external DATA, external response and collocated response fractions. `uniform` planes are DATA, ACK and recognition draws. Values are retained even for unused opportunities.
- `hops` lists all four potential channel indices. `subevent_flags` bits 0–6 mark DATA sent, DATA received, reply sent, reply heard, duplicate attempt, first delivery and positive confirmation. A heard reply can carry a negative acknowledgment. Count actual channel use only where bit 0 is set.
- `delivered`, `confirmed` and `miss` are receiver acceptance, sender confirmation and receiver failure. `first_delivery_us` is DATA completion time relative to event start, one of 560, 1560, 2560 and 3560 µs, with −1 on a miss.

### Compact NPZ fixtures

| File | Arrays and indexing |
|---|---|
| `bridges_primary.npz` | Eight arrays `external_ab` and `collocated_ab` with binary start and end states a, b. Each [512, 2] row gives the DATA and ACK overlap fractions from one conditional path. Keep both columns paired. Only the local ACK column enters the radio calculation. |
| `static_choices.npz` | `scores` [4 scenarios, 4 horizons, 4 metrics, 38 maps, 6 starts]. Metrics are independent risk, Markov risk, Markov duplicates and Markov DATA. `scenario`, `horizon`, `metrics`, `map_id` and `counter` label the axes. `b1_index` is the marginal map by scenario. `choice20b` [4, 4, 9, 6] indexes scenario, horizon, policy row and start. `choice20c` [4, 11, 6] omits the fixed H50 axis. |
| `demo_21a_j0.npz` | S0, history 0, B0, first 50 events. `external_on_us` and `collocated_on_us` hold half-open ON spans. `overlap` and `uniform` each have shape [3, 50, 4]. `hops` and `subevent_flags` are [50, 4]. `risk`, `data`, `dup`, `response`, `actual_data`, `actual_dup`, `delivered` and `confirmed` are length 50. |
| `controller_s1.npz` | History 0, S1. `regime` labels 1200 events. `active`, `risk`, `miss`, `confirmed`, `actual_data` are [6 policies, 1200 events], `hops` adds a four-slot axis. `nd` and `activation_counter` label 24 assessments. `scores` [24, 2 models, 38 maps, 5 metrics] uses the current regime at each decision. Read `scenario`, `policies`, `models`, `metrics` and `b1_index` alongside the data. |
| `audio_events.npz` | Prefix `pre_` identifies S1, j=0, b=0. `post_` identifies S0, j=6, b=5. Each set includes the scalar keys, `counter` [208] and [4 policies, 208 frames] fields `risk`, `delivered`, `confirmed`, `first_delivery_us`, `actual_dup`, `actual_data`, `active`. `hops` and `subevent_flags` add four slots. `s0_j1_b5r` holds all [28, 208] risks for one additional session. |
| `audio_draws.npz` | The original Stage 22 `draws.npz`. Axis labels `j`, `profiles`, `policies`, `draw` span [32, 3, 4, 64]. `b` and `exact_adjacent` use these axes. `mask` adds 208 frames with True for loss. `D` and `weighted` add four `clips`. The latter contains the sampled distortion times mean multi-loss mass, zeroed on exact adjacent pairs to avoid double counting. |

Static choice rows follow [optimization.py](../src/afh/optimization.py). Stage 20C orders natural B0, B1, B2, B3, B4-D, B4-T then fixed36 B1 through B4-T. Stage 20B removes both B4-T rows and labels B4-D as B4. An unavailable row value must be masked before indexing.

## 3. Radio and static benchmark tables

| Pilot table | Rows | Observation and fields |
|---|---:|---|
| `20_channel_link` | 481 | Scenario, channel and activity. `desired_*`, `noise_*` and `*_on_dbm` are powers. Negative infinity denotes zero source power. `eta_*` are admitted fractions. `local_normalized_coupling` is relative to the peak. In 333 conditional rows `external_on` and `local_on` select the state and `sinr_*` is in dB. The other 148 rows use `activity_state=stationary_marginal` with state and SINR omitted. Their `per_*` values average error probabilities over the bridge distribution. |
| `20_kernel_checks` | 50 | Calibration, scenario and supported start/end state. Exact transition probability, path count, probability mass error, scalar cross-check and channel, plus maximum calibration standard errors. |
| `20_long_risk_concentration` | 12 | Scenario and session. `sum_expected_misses` sums conditional risk. `peak_event_index` identifies the largest term, whose counter, four space-separated channels, four DATA PERs and product are retained. `top1_share` and `top10_share` quantify concentration. |
| `20_selections` | 100 | Design set, scenario, policy and cardinality request. Read chosen K, map ID, estimated worst risk and duplicate count, threshold, feasibility, reason and exact/reduced search label together. The pilot includes a broader search than the later bank. |
| `20_validation` | 9 | Component test ID, observed value, expectation, tolerance, status and detail. |

For Stages 20B and 20C, `natural` searches across admissible cardinalities and `fixed36` fixes the smaller cardinality. Coverage denominators include all 65,536 circular starts. `n37`, `n36` and `n_none` partition starts. The available subset can contain a retained failed diagnostic. `n_own_pass` and `n_ref_pass` count passes under the named models. `mean_own_*` and `mean_ref_*` report the corresponding metrics for available choices. Screen disagreement fields in coverage tables compare **models**.

| Stage 20B table | Rows | Observation and fields |
|---|---:|---|
| `20B_bank` | 38 | Map index, ID, K, ascending enabled list separated by spaces and excluded channel. |
| `20B_coverage` | 144 | Scenario × horizon × nine policy rows. `ref_pass_given_available` conditions the numerator on availability. `near_tie_resums` and `threshold_resums` count numerical guard work. |
| `20B_screening` | 16 | Scenario and H. Candidate-level columns use 38 × 65,536 map-windows. B2 and B3/B4 columns count starts where the named decision conditions hold. |
| `20B_web_audit` | 4 | Full-map cycle mean and H50 percentage over threshold against rounded prior figures. `n_above` is an integer count of starts. |
| `20B_pilot_regression` | 56 | Scenario, model and metric, pilot and reproduced values, absolute discrepancy and status. |
| `20B_example_windows` | 6 | H50 external-only counters just above and below the full-map threshold. B0/B3/B4 map and costs under primary and audit bridges. |
| `20B_bridge_summary` | 4 | Group and model. Unique cases rescored using audit minus primary bridge estimates. Pass transitions, maximum absolute and signed mean changes by metric. |
| `20B_held_counts` | 200 | Primary and targeted held classification counts by scenario, scope, policy and model. |
| `20B_held_paired_summary` | 560 | Paired starts by group, scenario, scope, comparison and metric. Includes same-map counts and signed difference summaries. `cross_scope` compares fixed36 minus natural for one policy. |

| Stage 20C table | Rows | Observation and fields |
|---|---:|---|
| `20C_coverage` | 44 | Scenario × eleven policy rows at H50. Separates retained own failures and choices unavailable for replay. |
| `20C_objective_summary` | 24 | Scenario, scope and B3/B4-D/B4-T policy. Six Markov costs averaged over joint starts. `n_missing` records excluded starts. |
| `20C_objective_pairs` | 144 | Same common support, each ordered policy comparison and metric. `n_map_change` counts different choices. Signed counts, mean and extrema describe cost differences. |
| `20C_reference_audit` | 15 | Previously reported scope, sample size, policy and metric checked against stored precision and tolerance. |
| `20C_diagnostic_counts` | 3 | Candidate ratio strata with open left and closed right endpoints. `inf` leaves the top stratum unbounded. Requested, selected and unavailable slots are separate. |
| `20C_diagnostic_targets` | 24 | Stratum, slot, candidate count, target and actual rank, start, ratio of B2 Markov risk to threshold, minimum circular separation, skipped candidates and status. |
| `20C_calibration_summary` | 24 | Stratum, model and bridge sample sizes. `n_forward` counts forward cases. `flips` counts threshold changes and `close` identifies cases within 10% of threshold at either calibration. |
| `20C_held_counts` | 248 | As in 20B, with stratum and totals of case-episodes and case-frames. Several cases can reuse the same underlying path. |
| `20C_held_policy_summary` | 770 | Held values across available starts by group, stratum, scenario, scope, policy and metric. Reports mean, quantiles and extrema with unavailable count. |
| `20C_held_paired` | 1408 | One start and ordered comparison per group, stratum, scenario and scope. Map IDs, statuses and K on both sides, paired episode offset and count, and seven paired differences with SD, interval and direction. |
| `20C_held_paired_summary` | 560 | Across-start summaries with pair availability, same-map and direction counts, quantiles and counts of intervals below, above or containing zero. |

### Held classification

In the two `held_counts` tables `unique` counts a retained map case once even when multiple policies choose it. `all` is a pooled scenario label. Do not add these aggregates to their constituent rows. A resolved held pass has its upper confidence limit at or below the threshold. A resolved failure has its lower limit above the threshold. `n_pass` and `n_fail` count agreement with a resolved result. `n_false_pass` and `n_false_reject` count disagreement with a resolved result. `n_ambiguous` contains intervals spanning both decisions. `n_unavailable` covers missing choices. Logarithmic errors require both probabilities positive, with `n_log_defined` as denominator. The separate targeted or diagnostic rows cannot be pooled with the primary grid for a frequency estimate.

## 4. Dynamic controller tables

`nd` and `na` are decision and planned activation events. `cd` and `ca` are their wrapped counters. `active` is the incumbent, `raw` is the proposal before recovery checks, `chosen` is the decision and `applied` is the observed map at activation. Suffixes `_id`, `_K` and `_excluded` give representations of the same map. A request precedes its activation by five events.

| Stage 21A table | Rows | Observation and fields |
|---|---:|---|
| `21A_sessions` | 576 | 32 histories × three profiles × six policies. All 6000 events contribute to session costs. Realized `actual_*` are rates or mean counts per payload. `frames_K36` and `frames_K37` count time at each K. `unique_channels` counts channels actually used. `requests`, `changes`, drops, swaps, restorations, reinsertions, dwell and recovery describe map dynamics. |
| `21A_epoch_summary` | 108 | Profile, policy and complete-window subset. All, stable, transition, lag transition, active transition and fallback subsets can overlap. Counts and fractions cover passes, exceedances, changes of classification and held exceedances following a forecast pass. `mae_*` averages absolute differences. |
| `21A_fallbacks` | 209 | Only no-feasible-choice decisions. Allowed bank, proposal, raw and incumbent costs, recovery streak, own/common forecasts, activation, timings and later label diagnostics are retained even when the fallback keeps the current map. |
| `21A_fixture_prefix` | 12 | Policy and controlled continuation. Identical prefix state, selected map and pending activation at event 105 test causal behavior under different future labels. |
| `21A_assessment_runtime` | 6 | Policy, number of assessments, median, 95th percentile and maximum in µs, lookup and selection medians and total assessment seconds. Historical host timings exclude actual radio signaling. |
| `21A_reason_counts` | 78 | Profile, policy and reason. Assessments, requests, full raw/chosen counts, qualifying checks and mean risks by model. |
| `21A_miss_runs` | 74 | Nonempty half-open [start, end) runs of actual receiver misses. Includes initial map, scenario and switch/activation crossing flags. A session with zero runs is present in `21A_sessions`. |
| `21A_recovery` | 4424 | Reduced-map spells by session. Start/end events, initial map, first and last omission, duration, exit status, release request, prior switches, first qualifying and first eligible assessment, delays, holds and urgent bypass. Censoring leaves unresolved times missing. |
| `21A_stress_example` | 50 | One horizon at event resolution. Decision and activation, known and actual labels, forecast, held epoch and event risks, realized miss, attempts and planned hops `ch1` through `ch4`. |

The first five events and last 45 events enter startup and tail fields. Complete-window statistics use the 119 intervening 50-event windows. Decision-lag and request-lag diagnostics intersect those ranges. A lag transition occurs after assessment through activation. An active transition occurs after the first event of the scored window through its end. A stale frame uses a different gate than the decision assumed. `realized_scenario_risk` uses observed labels in the model for diagnosis. `stale_model_delta` is this value minus common forecast. `trajectory_delta` is held risk minus this diagnostic. `own_error` and `common_error` subtract held risk from the indicated forecast.

Recovery qualification tests the incumbent and full-map margin. Eligibility records an unguarded full-map proposal without fallback. `delay_ms` and `since_eligible_ms` measure time from their respective first assessments to spell end. `margin_holds` and `one_check_holds` distinguish a missed margin from waiting for the second consecutive qualifying assessment. Use the explicit censoring field before interpreting delays.

## 5. LC3 evaluation tables and audio

Each Stage 22 session contains 28 blocks of 208 consecutive events, 5824 positions. `full_` fields use 6000 radio events. The last 176 remain outside the clip analysis. A profile-policy result averages 32 independent histories with 896 blocks and 186,368 audio positions. Do not count the four clips as additional histories.

| Stage 22 table | Rows | Observation and fields |
|---|---:|---|
| `22_codec` | 4 | Per clip, sample rate in Hz, total and aligned sample counts, delay and measured lag in samples, codec-only error and SNR, peak magnitude, clean energy, distortion bound factor and source/encoded/decoded digests. |
| `22_controlled` | 8 | Clip and deliberately imposed erasure set, distortion, WAV and PCM hash. Single frame 55 or burst 55–57 exercises concealment. |
| `22_examples` | 16 | Kind, profile, history, block, clip, policy, zero-based space-separated lost frames, mask hash, distortion, PCM and WAV digests and archived path. Predeclared and post hoc playback serve different purposes. |
| `22_radio_sessions` | 384 | Per session, included and full radio risks, misses and runs, block loss categories, expected attempts and actual counts, map and used-channel statistics. `actual_received_unconfirmed`, `actual_unconfirmed` and `actual_confirmed` here are **counts**. |
| `22_radio_counts` | 12 | Profile-policy totals, risk means and maximum run lengths. Actual adjacent misses can cross excerpt boundaries. |
| `22_prob_sessions` | 384 | Block-average conditional probabilities and expected counts per session with sample count and draw digest. |
| `22_prob_summary` | 12 | Distributions over histories for each profile and policy. Includes empirical risk and total block and miss counts. |
| `22_prob_paired_summary` | 18 | Six matched policy contrasts per profile for conditional and empirical radio quantities. |
| `22_audio_sessions` | 1536 | Session and clip, realized mask distortion, exact weighted contributions, sampled remainder, estimated total, simulation SE, bound and draw counts. |
| `22_audio_paired` | 2304 | Session and clip with ordered policy pair. Signed component differences, paired simulation SE and lower/upper limits on the true difference of remainders. |
| `22_audio_summary` | 48 | Profile, policy and clip, distributions over 32 histories for realized and expected distortion and their components. |
| `22_audio_paired_summary` | 72 | Profile, clip and pair, signed distributions, reductions and direction counts. The simulation SE accounts for paired draws. |
| `22_objective` | 48 | Condensed profile, clip and policy means, intervals, components, conditional simulation SE, residual bounds and sample sizes. |

**Probability fields.** `risk` is per frame. `expected_misses` in probability tables is per block, while the radio tables sum over the indicated positions. `p0`, `p1` and `p_ge2` partition a block into zero, one and at least two losses. `p2adj` requires exactly two adjacent losses, and `p_other` is the remaining multiple-loss probability. `expected_adjacent` counts neighboring lost pairs within a clip, including longer runs. `adjacent_rate` divides this count by 207.

**Distortion fields.** `realized` averages normalized squared error under actual masks. `single` and `adjacent` are exact contributions, `residual` estimates other multiple losses, and `expected` sums the three. `bound`, `residual_floor` and `residual_ceiling` refer to possible residual contribution, separate from statistical intervals. `mc_se` measures conditional draw uncertainty. See [the estimator](MODEL_AND_NOTATION.md#57-conditional-multi-loss-draws).

In `results/reference/audio/<clip>/`, `packets.npy` stores [208, 60] bytes. `packets.csv` gives frame `i`, start `t_us` and packet digest. `errors.csv` gives `D_single` and `D_two_adjacent` for losses beginning at i. The final row lacks an adjacent successor. `clean.wav` is the intact decode and `controlled_*.wav` the two imposed masks. Selected session decodes are under `results/reference/audio/recovered/<kind>/`. WAV hashes include headers. PCM hashes cover sample bytes.

## 6. Reading the complete historical evidence

The following paths are **inside each verified ZIP**, relative to its `results/` directory. Arrays retain their native labels and dimensions. These records support tracing a summary to its events, beyond the small local examples.

| Stage and member | Schema and join |
|---|---|
| 20 `selected_events.csv` | Scenario, map, audit and event index, counter, final state probabilities, expected counts, four channels and four pre-step sending probabilities. Use `scores.csv` and `selections.csv` for the proposal and `replay_sessions.csv` for held evaluation. |
| 20B `hops.npz` | `sequence_index` [38, 65536] maps bank row and counter to `unique_hops` [132345, 4]. Read the `map_id` axis before joining. |
| 20B `events_<scenario>.npz` | `scores` [2 models, 132345 ordered tuples, 5 metrics]. Metric labels identify risk, duplicate attempts, DATA attempts, unconfirmed and replies. Tuple index is shared with `hops.npz`. |
| 20B/20C `selections_<scenario>_H<h>.npz` | `choice` and `own_status` [policy rows, 65536]. Status 0 unavailable, 1 pass, 2 retained fail. `pass_bits` [2, 38, 8192] packs candidate pass flags in little bit order along the counter axis. 20B includes `full_risk`. 20C adds `ref_status` and `score_index` to locate selected results in `scores` [model, metric, case], with `score_map` and `score_c0` as checks. |
| 20B/20C `held_spans.npz` | `on_us` contains [start, end) intervals. Slice by source offset and count from `held_provenance.csv` for a group, start and episode. Preserve the scenario-independent path and draw identities when joining `held_choices.csv`, `held_episodes.csv` and `held_unique.csv`. |
| 20C `held_paired_episodes.npz` | `delta` [327680, 7] with `metrics` labels and row and episode indices. Use the available comparison's `episode_offset` and `n_episodes` in `20C_held_paired`. |
| 21A `model_table.npz` | `scores` [4 scenarios, 2 models, 3849 activation counters, 38 maps, 5 metrics]. Find the position of `ca` in `activation_counter` before indexing. The decision uses the label at `nd`. |
| 21A `schedule.npz` | `active` [32, 3, 6, 6000], `counter` [32, 6000], `regime` [3, 6000]. `decisions.csv` describes assessments, `activations.csv` actual changes, `epochs.csv` complete horizons. |
| 21A `rf/session_JJ.npz` | Zero-padded history. Two span arrays and [3, 6000, 4] overlap and packet uniform arrays. The same history supports all profiles and policies. |
| 21A `frames/session_JJ.npz` | Event fields [3 profiles, 6 policies, 6000 events], `hops` and `subevent_flags` add four opportunities. `sequence_index` joins the 20B ordered tuple bank. `active`, `regime`, `counter` and their labels identify the actual schedule. |
| 22 `frames/session_JJ.npz` | Corresponding [3, 4, 5824] slice using original policy positions 0, 1, 2 and 4. `source_policy_index` records the projection. Absolute event `n = 208*b + i` and `first_delivery_us` connect a receiver observation to audio. |
| 22 `probabilities.npz` | `p1` [32, 3, 4, 28, 208] and `p2adj` [32, 3, 4, 28, 207] give position-specific exact mask masses. Sum the last axis before averaging blocks to compare with `22_prob_sessions`. |
| 22 `audio/<clip>/error_tables.npz` | `single` and `adjacent` loss-error vectors, cumulative squared-error matrices indexed by loss onset and excerpt prefix, and cumulative clean energy. See `draws.npz` in section 2 for conditional multiple losses. |

### Example consistency checks

Run from the paper directory. These identities test denominator selection and distinguish a complete radio session from its audio slice.

```python
from pathlib import Path
import numpy as np
import pandas as pd

tables = Path("results/reference/tables")
keys = ["j", "profile", "policy"]
radio = pd.read_csv(tables / "22_radio_sessions.csv").set_index(keys).sort_index()
prob = pd.read_csv(tables / "22_prob_sessions.csv").set_index(keys).sort_index()
assert radio.index.is_unique and radio.index.equals(prob.index)
assert (radio.n == 28 * 208).all() and (radio.full_n == 6000).all()
assert (radio.miss_count + radio.omitted_miss_count == radio.full_miss_count).all()
np.testing.assert_allclose(prob.p0 + prob.p1 + prob.p_ge2, 1, rtol=0, atol=1e-12)
np.testing.assert_allclose(prob.expected_misses * 28, radio.expected_misses, atol=1e-12)
```
