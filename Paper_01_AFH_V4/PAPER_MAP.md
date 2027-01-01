# V4 manuscript-to-evidence index

[Start here](README.md) · [Reproduction guide](REPRODUCIBILITY.md)

This index follows the reviewed 28-page V4 manuscript, **Correlation-Aware Adaptive Frequency Hopping for Deadline-Constrained Bluetooth LE Audio**. All links below point to the V4 snapshot unless explicitly marked as preserved V3 context. The manuscript contains the complete definitions, derivations, assumptions, captions and limitations. It is supplied separately; use this index to locate the supporting code and evidence.

## Figures

| Paper figure | Saved figure or illustration | Code and numerical evidence |
|---|---|---|
| Fig. 1 — CIS event/subevent timing and response example | [Exact PDF (preserved V3 path)](../Paper_01_AFH_V3/reconciliation/figures/Bluetooth_CIS_Transport_Figure.pdf) | [Forward waveform](trajectory_step1/waveform/trajectory_phy.py), [response receiver](v4_recovery/bidirectional/receiver.py) |
| Fig. 2 — Smartphone/earbud coexistence model | [Exact PDF (preserved V3 path)](../Paper_01_AFH_V3/reconciliation/figures/Bluetooth_WiFi_Interference_System_Model.pdf) | [Forward receiver](trajectory_step1/waveform/trajectory_phy.py), [forward kernel](trajectory_step2/kernel/trajectory_kernel.py), [reverse receiver](v4_recovery/bidirectional/receiver.py) |
| Fig. 3 — Sampled trajectory and gated variance | [PDF](reconciliation/figures/Fig_Trajectory_PER_Model.pdf) | [Trajectory PHY](trajectory_step1/waveform/trajectory_phy.py), [waveform test](trajectory_step1/waveform/test_trajectory_phy.py) |
| Fig. 4 — Primary matched-cost AFH comparison | [PDF](reconciliation/figures/Fig_Step3_Matched_AFH_Replay.pdf) | [Summary by correlation time](trajectory_step3/replay/summary_all_taus.csv), [paired history intervals](trajectory_step3/replay/paired_all_taus.csv), [replay helper](trajectory_step3/replay/common.py), preserved V3 [driver](../Paper_01_AFH_V3/trajectory_step3/replay/run_replay.py), [history and crossed intervals](../Paper_01_AFH_V3/trajectory_step3/deliverables/figure_data.csv) and [plot](../Paper_01_AFH_V3/trajectory_step3/deliverables/make_figure.py) |
| Fig. 5 — Calibration sensitivity and independent direct mean validation | [PDF](reconciliation/figures/Fig_Step4_Calibration_Robustness.pdf) | [Figure data](reconciliation/figures/Fig_Step4_Calibration_Robustness_data.csv), [paired calibration](trajectory_step4/replay/paired_all.csv), [stationary predictions](trajectory_step4/direct/stationary_prediction.json), [direct trial](trajectory_step4/direct/direct_primary_result.json) |
| Fig. 6 — Exhaustive static-map diagnostics and same-map forecast error | [PDF](v4_recovery/evaluation/Fig_V4_Static_Recovery.pdf) | [Static replay](v4_recovery/evaluation/static_replay.py), [coverage](v4_recovery/evaluation/static_summary.csv), [same-map pairs](v4_recovery/evaluation/static_same_map_replay.csv), [MAE](v4_recovery/evaluation/static_same_map_mae.json), [remapping example](v4_recovery/evaluation/remap.json) |
| Fig. 7 — Adaptive regimes and operating costs | [PDF](v4_recovery/evaluation/Fig_V4_Adaptive_Recovery.pdf) | [Adaptive replay](v4_recovery/evaluation/adaptive_recovery.py), [scenario summary](v4_recovery/evaluation/adaptive_summary.csv), [contrasts](v4_recovery/evaluation/adaptive_contrasts.csv) |
| Fig. 8 — Stress cases and paired contrasts | [PDF](v4_recovery/evaluation/Fig_V4_Stress_Recovery.pdf) | [Scenario summary](v4_recovery/evaluation/adaptive_summary.csv), [contrasts](v4_recovery/evaluation/adaptive_contrasts.csv), [factor grid](v4_recovery/evaluation/factor_grid.csv); separate Erlang diagnostic: [code](v4_recovery/evaluation/gamma_recovery.py), [summary](v4_recovery/evaluation/gamma_summary.csv) |
| Fig. 9 — Window loss counts and native LC3 distortion | [PDF](v4_recovery/audio/Fig_V4_LC3_replay.pdf) | [Loss probabilities](v4_recovery/audio/pattern_probabilities.csv), [distortion results](v4_recovery/audio/audio_results.csv), [window risk](v4_recovery/audio/burst_window_results.json), [codec replay](v4_recovery/audio/lc3_markov.py) |

Figures 6–8 can be regenerated from public CSVs using [plot_recovery.py](v4_recovery/evaluation/plot_recovery.py); Figure 9 can be regenerated from the saved numerical outputs using [plot_audio.py](v4_recovery/audio/plot_audio.py), without replaying native audio. Figures 3–5 are preserved outputs; the original driver and figure-generation workflow is documented in [V3](../Paper_01_AFH_V3/README.md). Illustrations 1–2 are preserved in the sibling V3 directory and exactly match their V4 manuscript source assets. All nine figure assets were compared with the reviewed V4 Overleaf ZIP: seven PDFs were byte-identical; Figures 6 and 7 differed only in PDF creation-timestamp metadata, with identical rendered images. The frozen public scientific files were not replaced.

## Tables

| Paper table | Evidence |
|---|---|
| Table I — Synthetic link, interference and AFH setup | [V4 evaluation protocol](v4_recovery/evaluation/protocol.json), [trajectory waveform](trajectory_step1/waveform/trajectory_phy.py), [response calibration metadata](v4_recovery/bidirectional/response_calibration_metadata.json), [inherited physical-parameter configuration](review_gate/wireless/pinned/pilot.json). The inherited configuration is not the final V4 receiver/controller algorithm. |
| Table II — Stationary DATA loss and adjacent-pair risk, 8 ms | [Fixed-schedule primary sparse results](vid_stage/simulation/primary_sparse_result.json), [primary sparse figure data](vid_stage/simulation/primary_sparse_figure_data.csv), [multi-event analysis](v4_recovery/math/multievent_replay.json). |
| Table III — Frozen-position delivery/confirmation feedback comparison | [Frozen-position summary](v4_recovery/bidirectional/frozen_position_summary.json), [feedback evaluator](v4_recovery/bidirectional/evaluate_feedback.py), [response validation](v4_recovery/bidirectional/response_kernel_validation.json); separate direct waveform check: [direct joint summary](v4_recovery/bidirectional/direct_joint_summary.json). |

## Scientific analysis and validation

### Review supplements

- **Figure 6** uses six displayed curves and seven selectors for the 97-pair union. See the [original protocol](v4_recovery/evaluation/protocol_original.json) and [post-results clarification](v4_recovery/evaluation/protocol.json).
- **Observation delay** is a within-policy comparison across scenarios. The [32 pairs](v4_recovery/evaluation/activation_v1/observation_delay_pairs.csv) and [inclusive activation counts and interval](v4_recovery/evaluation/activation_v1/activation_diagnostics.json) supplement the frozen tables. The original `lag_gate_total` excludes the last transition.
- **Direct feedback** retains the [original summary](v4_recovery/bidirectional/direct_joint_summary.json). Use [version 2](v4_recovery/bidirectional/direct_joint_summary_v2.json) for bounded count intervals and explicit zero-variance flags. The separate [Table III estimates](v4_recovery/bidirectional/frozen_position_summary.json) are unchanged.

### Implementation index

| Manuscript topic | Implementation and supporting evidence |
|---|---|
| Sections II–III: waveform, chronological failure kernel, correlation and confidence bounds | [Forward waveform](trajectory_step1/waveform/trajectory_phy.py), [trajectory kernel](trajectory_step2/kernel/trajectory_kernel.py), [calibration](trajectory_step3/calibration/calibrate_bank.py), [V4 mathematical checks](v4_recovery/math/validate_v4_math.py) and [saved output](v4_recovery/math/validation.json) |
| Sections III–IV: joint delivery/confirmation, map selection, uncertainty and robustness | [Marked joint kernel](v4_recovery/bidirectional/joint_kernel.py), [static search](v4_recovery/evaluation/static_replay.py), [adaptive search/replay](v4_recovery/evaluation/adaptive_recovery.py), [parameter grid](v4_recovery/evaluation/robust_grid.py), [grid results](v4_recovery/evaluation/robust_grid_summary.json). Grid experiments are not a continuous-box certificate. |
| Section V: experimental methods | [Frozen evaluation protocol](v4_recovery/evaluation/protocol.json), [locked schedule metadata](v4_recovery/evaluation/schedule_lock.json), [calibration code](v4_recovery/evaluation/calibrate.py), [codec protocol](v4_recovery/audio/protocol.json) |
| Section VI: inter-event dependence, fixed-session counts and run risk | [Adjacent erasure](vid_stage/simulation/adjacent_erasure.py), [primary sparse estimator](vid_stage/simulation/primary_sparse.py), [multi-event replay](v4_recovery/math/multievent_replay.py), [results](v4_recovery/math/multievent_replay.json) |
| Appendices and validation | [Independent mathematical checks](v4_recovery/qa/independent_math_checks.py), [saved log](v4_recovery/qa/independent_math_checks.log), [dense/sparse parity](vid_stage/simulation/dense_sparse_parity.json), [independent numerical audit](vid_stage/simulation/audit_independent_result.json), [waveform/reverse validation](v4_recovery/bidirectional/reverse_validation.json) |

## Numerical consistency checks

- Figure 4, primary cost-matched comparison at 8 ms: 14.4192184 vs. 10.9961992 expected misses per million (B2-M vs B5-R) = 23.74% reduction, in that finite held bank and schedule.
- Figure 5: independent frozen-schedule mean-risk validation, 1 miss in 64,000 independent waveform trials, one-sided 95% upper mean-risk bound 74.120715 ppm. Its stationary prediction and calibration banks differ from the first comparison; do not mix those quantities.
- Figure 6: all 65,536 counters were evaluated for the static search; the same-map scatter contains 97 selected pairs. Selection is not a random independent sample.
- Table II: lower pair-start risk does not necessarily mean lower conditional next-loss probability. The paper reports these separately.
- Table III: a separate bidirectional model at 8,192 frozen positions, not the primary matched-cost experiment. Do not generalize its differences to all regimes.
- Figure 9: normalized native-decoder PCM error and loss probabilities; not perceptual MOS, subjective QoE, or measured device performance.

A public evidence file is not a substitute for the corresponding paper's assumptions and scope. The full study uses synthetic links, finite empirical receiver banks, and specific schedules. Refer to the manuscript for the analytical distinction between finite-bank predictions, calibration uncertainty and direct mean-risk confidence.
