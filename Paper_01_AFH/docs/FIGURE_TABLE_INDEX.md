# Provisional figure and table index

## Stage 26 · Matched persistence

[Three-panel figure](../results/stage26/26_matched_persistence.png) · [Vector PDF](../results/stage26/26_matched_persistence.pdf) · [Notebook 09](../notebooks/09_Matched_Persistence.ipynb) · [Interpretation](STAGE26_RESULTS.md)

The [plotter](../scripts/stage26/plot26.py) reads the [absolute rates](../results/stage26/summary.csv), [paired contrasts](../results/stage26/paired.csv) and [balance check](../results/stage26/matched_balance.csv). Negative risk differences favor B5-R. Bars show pointwise 95% intervals over 32 histories. The table gives exclusion time, calibrated factors and actual map changes per minute. The existing 2 ms data appear once.

## Stages 24 and 25 · Reviewer comparisons

| Exhibit | Inputs and interpretation |
|---|---|
| [24 · Threshold matching](../results/stage24_25/24_threshold.png) · [PDF](../results/stage24_25/24_threshold.pdf) | The upper panels show the [calibration sweep](../results/stage24_25/calibration.csv) and [locked factors](../results/stage24_25/factor.json). The lower panels compare B5-R with each simpler policy on held links. |
| [25 · Mismatch](../results/stage24_25/25_mismatch.png) · [PDF](../results/stage24_25/25_mismatch.pdf) | [Paired estimates](../results/stage24_25/paired.csv) compare B5-R with B2-M. Negative risk differences favor B5-R. Positive exclusion differences mean more time on 36 channels. |

[Notebook 08](../notebooks/08_Threshold_and_Mismatch.ipynb) reconstructs the primary comparison. Error bars are pointwise 95% intervals over 32 [paired histories](../results/stage24_25/blocks.csv). The [results](STAGES24_25_RESULTS.md) distinguish these intervals from the nine adjusted tests.

## Stage 23 · Robustness extension

[23_robustness](../results/stage23/23_robustness.png) · [Vector SVG](../results/stage23/23_robustness.svg) · [Notebook 07, section 2](../notebooks/07_Robustness.ipynb) · [Interpretation](STAGE23_RESULTS.md)

Both panels subtract B2-A from B5-R. Panel (a) measures expected misses per million offered payloads. Panel (b) measures the change in time with one channel excluded, in percentage points. At each external correlation time, 21 gray dots show [identifier–phase means](../results/stage23/23_cells.csv). The blue diamond and pointwise 95% interval use the 32 [paired history means](../results/stage23/23_blocks.csv) after averaging over those combinations. [plot23.draw](../scripts/stage23/plot23.py) reads both tables. [Protocol](../scripts/stage23/protocol23.json) · [Ten tables and their hashes](../results/stage23/completed.json).

## Frozen v1.0.0 exhibits

Use the IDs below when drafting. Each link opens a 300 dpi preview or the underlying numerical series. The [export directory](../results/reference/figures/) also contains matching SVG and PDF files. The [machine-readable crosswalk](../results/reference/figures/figure_index.csv) gives stage, population, source CSV, SHA-256, units, configuration, mode and rendering function. [Source map](../results/reference/manifests/source_map.csv) identifies every original table and configuration digest.

All rows use [reference.json](../configs/reference.json) and [studies.json](../configs/studies.json) for this edition. In [notebook 06](../notebooks/06_Publication_Results.ipynb), the code cell ID is **plot-** followed by the figure ID. Its table and plot use [series, panel and export](../src/afh/visualization.py). Full mode changes the source folder and records its own mode in the new manifest. Quick mode is for demonstrations only.

| Exhibit and data | Stage and table ID | Quantity and denominator |
|---|---|---|
| [system_01](../results/reference/figures/system_01.png) · [CSV](../results/reference/figures/system_01.csv) | 20 · T-system | Planned starts and deadlines in µs per event from [pilot.json](../configs/pilot.json) after component checks. The schematic also traces 21A control and 22 playback |
| [static_01](../results/reference/figures/static_01.png) · [CSV](../results/reference/figures/static_01.csv) | 20B · T-screen | Common-screen pass fraction, all circular starts per horizon, combined case. The table gives counts |
| [static_02](../results/reference/figures/static_02.png) · [CSV](../results/reference/figures/static_02.csv) | 20C · T-held | Mean conditional misses per million, equal weight per available primary start. Natural B1 lacks one start |
| [static_03](../results/reference/figures/static_03.png) · [CSV](../results/reference/figures/static_03.csv) | 20C · T-objective | Fixed-36 mean differences in misses per million, DATA and duplicates per payload. See [individual paired intervals](../results/reference/tables/20C_held_paired.csv) |
| [static_04](../results/reference/figures/static_04.png) · [CSV](../results/reference/figures/static_04.csv) | 20C · bridge sensitivity | Maximum absolute risk shift per million relative to 512 bridge paths, within each primary or diagnostic stratum |
| [dynamic_01](../results/reference/figures/dynamic_01.png) · [CSV](../results/reference/figures/dynamic_01.csv) | 21A · T-session | Mean session risk per million with pointwise intervals. Observed misses summed separately |
| [dynamic_02](../results/reference/figures/dynamic_02.png) · [CSV](../results/reference/figures/dynamic_02.csv) | 21A · guard ablation | Within-history change in updates per minute and mean enabled channels relative to B3-Direct |
| [audio_01](../results/reference/figures/audio_01.png) · [CSV](../results/reference/figures/audio_01.csv) | 22 · T-audio | Normalized error energy against clean LC3, multiplied by one million for display, 28 blocks per history |
| [audio_02](../results/reference/figures/audio_02.png) · [CSV](../results/reference/figures/audio_02.csv) | 22 · T-paired | Paired B5-R minus B2-A error × 10⁶. The table uses [all baselines](../results/reference/tables/22_audio_paired_summary.csv), recomputed from [sessions](../results/reference/tables/22_audio_sessions.csv) by [audio_intervals](../src/afh/metrics.py). Both hashes are in the source map |
| [audio_03](../results/reference/figures/audio_03.png) · [CSV](../results/reference/figures/audio_03.csv) | 22 · T-adjacent | Expected adjacent pairs per billion 208-frame blocks. Exact two-adjacent probability is separately retained |

Stage 21A and 22 intervals use 32 base histories and the Student multiplier for 31 degrees of freedom. Each endpoint is pointwise. A contrast uses matched differences within history. A resolved difference on one clip does not imply a simultaneous result. The campaign is a proof of concept with synthetic RF. Read [limitations](LIMITATIONS.md).

## Supporting investigations

- [01](../notebooks/01_Wireless_System_and_Interference.ipynb) and [02](../notebooks/02_CIS_and_Reliability.ipynb) show spectral coupling, source occupancy, nominal link curves, remapped hops and conditional risk.
- [03](../notebooks/03_AFH_Optimization.ipynb) retains the map cloud, scenario sensitivity and start-specific paired tradeoffs. The [target list](../results/reference/tables/20C_diagnostic_targets.csv) belongs only to the disagreement diagnostic.
- [04](../notebooks/04_Dynamic_AFH_Controller.ipynb) exposes pending changes, a stale forecast, sampled versus conditional loss, dwell and host timing. [Fallbacks](../results/reference/tables/21A_fallbacks.csv) and [recovery](../results/reference/tables/21A_recovery.csv) include adverse cases.
- [05](../notebooks/05_Real_Audio_Evaluation.ipynb) contains the predeclared and post hoc playback examples, controlled PLC, content waveforms and the realized versus expected comparison. [Masks and outcomes](../results/reference/tables/22_examples.csv) identify the examples.
