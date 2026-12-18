# Paper 01 · From the radio model to the figures

[Study guide](../README.md) · [Executed analysis](../notebooks/08_Threshold_and_Mismatch.ipynb) · [Decision replay](Decision_replay.ipynb) · [Sensitivity results](../docs/STAGES24_25_RESULTS.md)

A single Wi-Fi transmission can disrupt several Bluetooth retries on different frequencies. We ask how accurately a phone can evaluate a channel map and how much that accuracy changes delivery. The simulations separate reception at the earbud from confirmation at the phone. The LC3 evaluation uses recorded speech and music over simulated radio paths.

**Vector figures**  [1](Fig01_System.pdf) · [2](Fig02_Restoration.pdf) · [3](Fig03_Radio.pdf) · [4](Fig04_Validation.pdf) · [5](Fig05_Remapping.pdf) · [6](Fig06_Adaptation.pdf) · [7](Fig07_Robustness.pdf) · [8](Fig08_Sensitivity.pdf) · [9](Fig09_Audio.pdf)

## Read the evidence in order

| Manuscript | Question | Evidence |
| --- | --- | --- |
| Figs. 1–2, Table I, Algorithm 1 | When does a changed map take effect? | [Timing](../notebooks/02_CIS_and_Reliability.ipynb) and [controller](../notebooks/04_Dynamic_AFH_Controller.ipynb) |
| Figs. 3–5, Tables II–IV | Can a map protect a payload that would never have used the excluded channel? | [Map selection](../notebooks/03_AFH_Optimization.ipynb), [147 map and counter pairs](example_primary.csv), [worked example](example_window.csv) |
| Fig. 6, Table V | How do regime changes affect delivery, duplicates and restoration? | [Paired sessions](../results/reference/tables/21A_sessions.csv) |
| Fig. 7 | How does the advantage at equal thresholds change with interference duration? | [Stage 23](../docs/STAGE23_RESULTS.md) |
| Fig. 8 | Does the advantage survive calibration of the independent controller? | [Calibration](../results/stage24_25/calibration.csv), [paired differences](../results/stage24_25/paired.csv), [decision replay](decisions.csv) |
| Fig. 9, Table VI | Do fewer losses improve the decoded signal? | [Audio](../notebooks/05_Real_Audio_Evaluation.ipynb) and [original LC3 sessions](../results/reference/tables/22_audio_sessions.csv) |

## Read the matched comparison

For the same set of map and starting-counter pairs, retaining Wi-Fi persistence reduced mean absolute estimation error from 6.54 to 2.52 expected deadline misses per million. Does this improvement also lead to fewer missed deadlines once a simpler controller has a safety margin?

On the 21 evaluation links at 2 ms with fresh histories, B2-A averaged 13.670 expected misses per million and B5-R averaged 8.503. B2-M uses a stricter internal threshold chosen on separate links to match average time with one channel excluded. It averaged 9.155. The B5-R minus B2-M difference was −0.652 (95% paired interval −1.498 to +0.194). These data leave the incremental advantage unresolved. Calibration used B5-R's behavior and no delivery outcomes. The settings do not establish a universal cutoff.

![Expected risk, pointwise intervals and time with a channel excluded across ten conditions](Fig08_Sensitivity.png)

The diamond is the primary comparison. Filled circles mark the four stress contrasts that passed Holm adjustment across nine tests. Blue favors B5-R and orange favors B2-M. The final row has its own horizontal scale. In all four cases the policy with lower risk also excluded a channel for longer. The adjacent column gives the difference in exclusion time in percentage points. The constant 100-per-million target applies to the window mean under the evaluation model. No hardware or perceptual claim follows from that target.

## Where the policies disagree

This additional breakdown was chosen after inspecting the nominal results. It partitions the same 4,032,000 offered payloads, without additional trials. Each contribution divides by all payloads across the run. Negative values favor B5-R.

| Active maps | Events | Share | Contribution per million |
| --- | ---: | ---: | ---: |
| Same map | 3,668,790 | 90.992% | 0.000 |
| Only B5-R excludes | 46,195 | 1.146% | −0.536 |
| Only B2-M excludes | 46,290 | 1.148% | +0.108 |
| Both exclude different channels | 270,725 | 6.714% | −0.224 |
| **Total** | **4,032,000** | **100%** | **−0.652** |

Timing disagreements contributed −0.428 per million. The groups depend on both policies, including their restoration history. The decomposition is descriptive. It cannot isolate a causal effect or replace the primary comparison. The final two rows of [the CSV](decisions.csv) are a subtotal and the overall total. [Per-link and history contributions](by_link_and_history.csv) retain the 32 shared histories needed for the paired analysis.

## Reproduce from the Paper_01_AFH folder

Use the [project environment](../README.md) with assertions enabled. Choose unused output folders. The first three commands read saved inputs. The last regenerates both schedules for every link on the nominal test grid, verifies each schedule against the committed digest and checks every session mean. It requires the Stage 23 and Stage 24–25 inputs already in the checkout.

```powershell
python -B publication/check_matched.py
python -B publication/rebuild_original_figures.py --out results/generated/figures-original
python -B publication/plot_sensitivity.py --out results/generated/figure-08
python -B publication/replay_decisions.py --out ../paper01-replay --jobs 2
```

The original plots use the archived reference data and Stage 23 tables. The small example files retain the earlier static replay and worked-example inputs. The marginal table contains the stationary rows of the [channel table](../results/reference/tables/20_channel_link.csv). The new figure uses the [Stage 24–25 tables](../results/stage24_25/). For a complete rerun of those simulations, use the [study protocol](../docs/STAGES24_25.md). For the original raw inputs and native codec requirements, see the [reproduction guide](../docs/REPRODUCIBILITY.md).

The original study and the matched study use different simulation histories. Reproducing a run on another computer with the same seed checks reproducibility and supplies no extra independent observations. The matched tests measure transport outcomes only. They introduce no new LC3 recordings or listener tests.
