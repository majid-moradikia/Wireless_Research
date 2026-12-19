# Paper 01 experiment catalog

This catalog separates the historical inputs, the five completed v1 studies and the studies left open. The [archive inventory](../results/reference/manifests/archives.csv) pins the original ZIPs by SHA-256. The [source map](../results/reference/manifests/source_map.csv) traces local extracts back to those bundles. See [reproducibility](REPRODUCIBILITY.md) for running them and [validation](VALIDATION_REPORT.md) for checks performed on this checkout.

## 1. Historical evidence and reused inputs

The 16 December 2026 r38 handoff records the earlier work below. These dates identify the handoff and the later run records. The original WLAN files have separate relative time bases and provide no synchronized wall clock.

| Earlier material | Role in the present package |
|---|---|
| Physical model and hopping checks through Stage 13 | Source lineage of the CSA #2 implementation, receiver coupling, GFSK PER lookup tables and event replay. Earlier trace-conditioned loss results are supplementary. |
| Stage 14B and Stage 15 | Three separate NIST WLAN profiles, trace checks and desired-link sensitivity. [Profile inventory and limitations](../data/wifi/README.md). The final simulations generate their own activity. |
| Stages 16A and 16B | Earlier codec integration included synthesized speech. Only the four prepared **real** Stage 16B excerpts, their attribution and codec reference material enter Stage 22. Earlier estimates contribute no observations. [Recordings and changes](ATTRIBUTION.md). |
| Stage 17 and Stage 18 | Equal-cardinality comparisons and independent versus Markov scoring of frozen maps. The 45 selections used in Stage 18 reduce to 26 distinct recording/map pairs across five scenarios. Those 130 comparisons remain separate from the 38-map benchmark. |
| Stage 19A | Four-attempt pattern sensitivity and an independent check. The exploratory 16-pattern estimate improved some prediction errors but admitted additional failing maps on earlier high-cardinality checks. It did not replace the Markov reference. |

## 2. Validated synthetic campaign

Times are UTC on **17 December 2026**, taken from the original run headers or Stage 22 configuration. They identify the historical evidence, independent of any subsequent rerun. Each packed driver reads its own verified inputs. A later stage never silently consumes a new selection from an earlier rerun.

| Stage | Original time | Driver inside the result package | Question | Starting point in the checkout |
|---|---|---|---|---|
| 20 | 18:41:44 | `run_pilot.py` | Do radio, hopping, state transitions and a static selection agree with their checks? | [Component checks](../results/reference/tables/20_validation.csv) |
| 20B | 19:18:31 | `stage20b.py` | What changes across every possible activation counter and four horizons? | [Coverage](../results/reference/tables/20B_coverage.csv) |
| 20C | 20:05:15 | `stage20c.py --packed-inputs` | What changes when the model or secondary objective changes? | [Held comparisons](../results/reference/tables/20C_held_paired.csv) |
| 21A | 20:42:44 | `stage21a.py --packed-inputs` | Can a scheduled change and guarded restoration work causally on continuous histories? | [Sessions](../results/reference/tables/21A_sessions.csv) |
| 22 | 21:56:02 | `stage22.py --packed` | How much additional waveform error does transport induce on the four recordings? | [Objective results](../results/reference/tables/22_objective.csv) |

The [pilot configuration](../configs/pilot.json) specifies the common physical assumptions. The later result packages carry their own `results/config_resolved.json` or, for Stage 22, `results/config.json`. Later experiment settings take precedence over pilot-only scope and planned options. The [offline driver](../scripts/reproduce_archives.py) names the original auditors and comparison tables.

### 20 · Static pilot and model checks

The four scenarios are quiet, external only, collocated only and combined. At activation counter 1,000, each candidate uses 50 events of 10 ms. The test includes every map with 36 or 37 channels and shortlisted exclusions at 33–35 channels. All four scenarios retained 37 channels under the maximum-cardinality rule. The fixed-size comparisons and the separate wrap check at 65,520 test different questions. The wrap check does not trigger reselection.

Selection precedes the separate 128 matched episodes of 50 events and three descriptive 60-second static sessions. The matched paths use seed 3001. Static sessions pair starts 1,000, 21,845 and 65,520 with seeds 3101, 3102 and 3103. Packet streams use `[4001, phase, session, kind]` with phase 0 for matched and 1 for long sessions, and kinds 0–2 for DATA, ACK and recognition.

### 20B · Counter and horizon sensitivity

For each scenario, enumerate all 65,536 initial counters and hold one map for 10, 50, 100 or 200 events. The bank contains the full map and every single exclusion. Nine natural or fixed-size policy rows per start yield 9,437,184 selections. The 79,691,776 feasibility flags cover two risk models, 38 maps, four scenarios and four horizons. Overlapping circular windows are a deterministic census.

The held H50 comparison uses 64 independent stationary episodes at each of 32 grid starts `2048 × j` and eight additional threshold probes. The probes take four full-map Markov scores on either side of the target under external activity, ordered by distance to threshold with circular spacing of at least 50 events. They remain separate from the grid. [Screening](../results/reference/tables/20B_screening.csv) and [held classifications](../results/reference/tables/20B_held_counts.csv) use different denominators.

### 20C · Objectives and disagreement

Keep the H50 bank and the original nine policy rows. Add natural and fixed-36 B4-T, giving 2,883,584 selections. The [static notebook](../notebooks/03_AFH_Optimization.ipynb) and [selector](../src/afh/optimization.py) show the exact ordering. Stage 20B's B4 becomes B4-D. B3 prioritizes delivery risk at the largest feasible size. Within size, B4-D prioritizes duplicate attempts, then risk. B4-T prioritizes total DATA, then duplicates, then risk. Final ties use the ascending enabled tuple.

The independent primary evaluation uses 32 grid starts × 128 episodes. The separate diagnostic requires a natural B2 independent pass, a common Markov failure on that map and an available B3 map. Divide B2's Markov risk by the target. Select eight starts each from the intervals (1, 1.1], (1.1, 1.5] and above 1.5 by the prescribed rank and spacing rule. These 24 targeted starts use 512 episodes each under external-only and combined gating. [Target list](../results/reference/tables/20C_diagnostic_targets.csv).

Together these yield 16,384 independent RF episodes and 819,200 RF frame positions. Applying the 729 distinct scenario/map/start cases yields 161,664 episode records and 8,083,200 scenario-map frame positions. Repeated selections share outcomes. The larger counts do not increase the number of independent histories. Eligibility and selected maps stay locked throughout replay and calibration checks.

### 21A · Causal chronological control

The [controller notebook](../notebooks/04_Dynamic_AFH_Controller.ipynb) steps through the [decision rule](../src/afh/controller.py). Each of 32 independent, continuous 60-second histories starts at counter `2048 × j`. S0 enables both sources. S1 and S2 cycle through quiet, external, combined, local and quiet. Boundaries are 173, 516, 863 and 1,037 modulo 1,200 events for S1 and 37, 83, 127 and 169 modulo 200 for S2. Gates change source effects while the underlying paths continue.

The six policies are B0, B1-A, B2-A, B3-Direct, B5-R and B5-T. Every 50 events a controller forecasts the next 50 events starting five events ahead at the activation counter. The known current label is held fixed for this forecast. The old map stays installed during the delay. A qualifying guarded return requires two consecutive full-map forecasts at or below 80% of the target with a feasible incumbent. Urgency waives that guard only. An empty feasible set triggers a flagged minimum-risk fallback.

There are 69,120 assessments, 9,555 coordinated changes, 3,456,000 policy-frame evaluations and 13,824,000 scheduled subevent positions. Each of 576 session rows includes five startup and 45 final partial-epoch frames. The [epoch comparisons](../results/reference/tables/21A_epoch_summary.csv) cover the remaining 119 complete windows per row, 68,544 in total.

### 22 · Native codec and frozen radio results

The [audio notebook](../notebooks/05_Real_Audio_Evaluation.ipynb) reuses Stage 21A B0, B1-A, B2-A and B5-R receive masks and full-path conditional miss probabilities. No additional RF history is drawn. At 16 kHz mono, each 10 ms frame is 160 samples and encodes to 60 bytes. The four 208-frame excerpts give 832 packets. Delay alignment is 40 samples. The native decoder uses one packet per successful receiver DATA delivery and NULL-packet concealment for a miss.

Each session retains 28 consecutive blocks of 208 events beginning at event 0. The 176-event tail stays in the radio analysis only. Codec state resets for each excerpt. Radio time and counters continue. The resulting 10,752 RF blocks contain 2,236,416 positions and support 43,008 content replays. Exact terms cover zero, singleton and exactly two adjacent erasures. The residual uses 64 conditional draws per history, profile and policy. Of 24,576 draws, 340 were adjacent-only cases with zero residual weight. Each mask is shared by all four clips.

The [illustrations](../results/reference/tables/22_examples.csv) distinguish S1 history 0 block 0, specified in advance, from S0 history 6 block 5, the first differing B0/B5-R mask identified after replay. The [controlled PLC examples](../results/reference/tables/22_controlled.csv) deliberately erase frame 55 or frames 55–57. They do not contribute to the empirical loss counts.

## 3. Seed and pairing register

Seeds are literal integers. For the replay streams below, the list is the ordered entropy input to NumPy `SeedSequence` with PCG64. For the radio stages stream IDs 0–4 mean external, collocated, DATA, ACK and recognition. A skipped packet does not shift any future draw.

| Component | Locked input | Purpose |
|---|---|---|
| Primary bridges | 2001 external, 2002 collocated | 512 conditional 1 ms paths per enabled source and positive boundary pair |
| Pilot audit | 2101, 2102 | Separate 512-path calibration |
| Stage 20B and 20C sensitivity | 2201, 2202 | 2,048 paths on locked choices |
| Stage 20C additional audit | 2301, 2302 | 8,192 paths on locked choices |
| Stage 20B replay | `[20201217, c0, episode, stream, 20]` | The original master is **20201217**, distinct from Stage 20C |
| Stage 20C replay | `[20261217, c0, episode, stream, 20]` | Fresh held paths shared across selected maps |
| Stage 21A replay | `[20261218, j, stream, 21]` | One source pair and three 6,000 × 4 packet planes per history |
| Stage 22 residual draws | `[20261220, j, profile_index, 22]` | Matched draw indices across policies, shared masks across clips |

## 4. Review boundary

The frozen v1.0.0 campaign ends at Stage 22. Stage 21B sensing remains deferred. Reference rendering and quick demonstrations add no experimental observations. See [limitations](LIMITATIONS.md) before comparing policies.

## 5. Stage 23 · Stationary robustness

This exploratory extension crosses eight hopping identifiers, four two-path phases and three external correlation times in S0. It reuses the 38-map bank, known statistics, recovery rules and activation timing. The primary comparison is B5-R minus B2-A at 2 ms for the 21 combinations with both inputs new. The replication unit is history `j`. Each of the 32 histories couples all settings and policies. B0 provides context.

The historical anchor (20261218) and two-setting software check (23012026) remain separate from evaluation (23012027). Each seed starts PCG64 streams indexed by `[master, j, stream, 21]`. The calibration seeds remain 2001 and 2002. [Protocol and reasoning](STAGE23.md) · [Estimates and scope](STAGE23_RESULTS.md) · [Independent checks](STAGE23_VALIDATION.md).

## 6. Stages 24 and 25 · Threshold matching and sensitivity

The [shared design](../scripts/stage24_25/protocol.json) calibrates two factors on seven separate hopping identifiers, three phases and offset starting counters. B2-M matches the fraction of time with one channel excluded. B2-U targets map changes per minute and appears only in the nominal comparison. The common target remains 100 expected misses per million.

The [runner](../scripts/stage24_25/run.py) separates smoke seed 25012410 from full seed 25012411. The primary nominal estimate averages 21 B5-R minus B2-M differences within each of 32 histories before inference. Nine additional B5-R versus B2-M tests share one Holm adjustment. [Protocol guide](STAGES24_25.md) · [Findings](STAGES24_25_RESULTS.md) · [Audit](STAGES24_25_VALIDATION.md).

## 7. Stage 26 · Matching across persistence levels

The [protocol](../scripts/stage26/protocol.json) specifies one exclusion-time calibration per external correlation time. The 8 ms contrast is primary. The 0.25 ms contrast is exploratory. The 2 ms point comes from Stage 24. Seed 25012411 pairs histories across settings and policies. Seed 26012610 is reserved for smoke checks. [Notebook 09](../notebooks/09_Matched_Persistence.ipynb) · [Study design](STAGE26.md) · [Results](STAGE26_RESULTS.md) · [Verification](STAGE26_VALIDATION.md).
