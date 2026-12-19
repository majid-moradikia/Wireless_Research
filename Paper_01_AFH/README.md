# Deadline-constrained, correlation-aware adaptive frequency hopping for Bluetooth LE Audio

**Majid Moradikia** · Working title · Unpublished · Private review v1.0.0

A packet can fail on several successive channels while the same transmitter is busy. A poor acknowledgment can cause extra transmissions even after the receiver has the audio. This project tests whether the order of a finite hop sequence helps choose a channel map under a delivery deadline, then traces the consequences through a delayed controller and a real LC3 decoder.

**[Open the executed overview](notebooks/00_Research_Overview.ipynb)** · [Read the validation report](docs/VALIDATION_REPORT.md) · [Inspect the exhibits](docs/FIGURE_TABLE_INDEX.md) · [Reproduce the study](docs/REPRODUCIBILITY.md)

![Payload, radio and activation paths](results/reference/figures/system_01.png)

## 1. Read the experiment

Each notebook stands alone. Saved figures and tables can be read immediately. For interactive audio, open the trusted local copy in JupyterLab or play the [individual WAVs](results/reference/audio/). Some hosted notebook viewers suppress HTML controls.

| Notebook | Start here to investigate |
|---|---|
| [00 · Research overview](notebooks/00_Research_Overview.ipynb) | The deadline, system diagram and ordered-risk example |
| [01 · Wireless system and interference](notebooks/01_Wireless_System_and_Interference.ipynb) | Directional coupling, source activity, interference overlap and link error tables |
| [02 · CIS and reliability](notebooks/02_CIS_and_Reliability.ipynb) | CSA #2, remapping, the deadline, duplicate traffic and conditional probabilities |
| [03 · AFH optimization](notebooks/03_AFH_Optimization.ipynb) | Candidate ranking, all-counter coverage, held results and disagreement diagnostics |
| [04 · Dynamic controller](notebooks/04_Dynamic_AFH_Controller.ipynb) | Reassessment, activation lag, restoration, fallback, exposure and stale forecasts |
| [05 · Real audio](notebooks/05_Real_Audio_Evaluation.ipynb) | Native packets, receiver masks, concealment, listening examples and rare-event weights |
| [06 · Publication results](notebooks/06_Publication_Results.ipynb) | Ten linked exhibits, paired intervals and adverse results |
| [07 · Robustness](notebooks/07_Robustness.ipynb) | Stage 23 transport risk and channel exclusions across 96 settings |
| [08 · Threshold and mismatch](notebooks/08_Threshold_and_Mismatch.ipynb) | Stage 24 matches operating costs on separate calibration links. Stage 25 tests nine changes in assumptions or traffic. |
| [09 · Matched persistence](notebooks/09_Matched_Persistence.ipynb) | Stage 26 compares B5-R with B2-M after matching exclusion time separately at 0.25, 2 and 8 ms. |

**Stage 23 extension.** The first seven notebooks and reference exhibits describe the frozen v1.0.0 campaign. Stage 23 adds a stationary radio comparison with its own [protocol](docs/STAGE23.md), [results](docs/STAGE23_RESULTS.md) and [validation record](docs/STAGE23_VALIDATION.md). It uses a separate runner and leaves the original LC3 evaluation unchanged.

**Stages 24 and 25.** Does accounting for persistent Wi-Fi activity still improve delivery when a simpler controller excludes a channel about as often? Follow the [study guide](docs/STAGES24_25.md), [results](docs/STAGES24_25_RESULTS.md), [saved tables and figures](results/stage24_25/) and [validation record](docs/STAGES24_25_VALIDATION.md). The two stages share a calibration and use fresh paired histories on the Stage 23 link grid.

**Stage 26.** How does Wi-Fi persistence affect the comparison at similar channel exclusion time? The study combines two new settings with the archived 2 ms result. [Design](docs/STAGE26.md) · [Findings and figure](docs/STAGE26_RESULTS.md) · [Verification and reproduction](docs/STAGE26_VALIDATION.md) · [Saved outputs](results/stage26/)

## 2. Start on Windows

In PowerShell, change to **Paper_01_AFH** in the clean checkout. The reference host ran Windows 11 x64, CPython 3.12.10 and JupyterLab 4.7.0. Use a new virtual environment. Setup needs a package index or equivalent offline wheel cache. After installation, the review is offline.

```powershell
python --version
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip install --no-build-isolation --no-deps -e .
& $python -m pip check
& $python scripts/verify_results.py
& $python -m pytest -q
& $python -m jupyterlab
```

Use **Restart Kernel and Run All Cells** with the installed Python environment. With no mode variable, the notebooks open in reference mode. For native re-encoding and full tests, configure the verified LC3 directory before launching Jupyter. The Windows reference uses MSYS2 UCRT64 liblc3 1.1.3-1. [Native setup, Linux notes, notebook execution and troubleshooting](docs/REPRODUCIBILITY.md) describe exact options and platform limits.

## 3. Choose an execution mode

Always give a fresh output directory. Run these commands separately with the Python environment above. **Full** requires [the five authenticated result ZIPs](docs/ARTIFACTS.md). This example assumes the original private backup is two levels above this directory. Keep the path short on Windows.

```powershell
& $python scripts/run_all.py --mode reference --config configs/reference.json --out results/generated/review01
& $python scripts/run_all.py --mode quick --config configs/quick.json --out results/generated/demo01
$archives = "../../Private_backup_Paper01_v1/Paper_01_AFH"
& $python scripts/download_artifacts.py --archives $archives
& $python scripts/run_all.py --mode full --config configs/full.json --archives $archives --out ../../FullReview01
& $python scripts/run_all.py --mode full --stage 22 --archives $archives --out ../../AudioReview01
```

| Mode | What runs | Observed time on the review host |
|---|---|---|
| Reference | Verify hashes and 87 numerical checks, regenerate ten sets of plots from archived tables | 20.9 s |
| Quick | Rebuild a 50-event radio example and score 38 maps at one start. Outputs are demonstration data | 5.5 s |
| Full | Rerun all five pinned drivers on frozen inputs, audit raw histories, recompute choices with the package, check metrics and export panels | 519.9 s for drivers and original checks, plus package verification and rendering. Largest sampled process-tree working set 624 MiB |
| Full, Stage 22 only | Reuse frozen Stage 21A histories to encode, decode and evaluate audio, then verify | 153.1 s in a separate concurrent run |

Timings are hardware and load dependent. The full run does not substitute a newly selected map or a fresh set of radio histories into a later locked experiment. The [study configuration](configs/studies.json) summarizes the original parameter sets and pins their complete archived versions. [Pilot inputs](configs/pilot.json) contain the physical parameters. Each mode has its own JSON. The [experiment catalog](docs/EXPERIMENT_CATALOG.md) documents seeds, time bases and pairing.

## 4. Interpret the benchmark

For each 10 ms isochronous event, one payload has four planned opportunities and a 4 ms deadline. $K$ counts enabled data channels. $H$ counts consecutive events. The screen requires mean modeled receiver miss risk $R\leq\epsilon=10^{-4}$. The final bank includes all 37 channels and each single exclusion. Highest feasible cardinality takes priority in the natural static comparison. A separate fixed-36 diagnostic isolates the objective. A bank failure leaves smaller maps untested.

| Label | Rule and role |
|---|---|
| B0 | Always enable all 37 |
| B1, B1-A | Marginal DATA-error ranking and independent screen, adapted in the controller |
| B2, B2-A | Independent finite-sequence risk, static and adaptive |
| B3, B3-Direct | Primary static correlation-aware risk rule and direct controller comparison |
| B4-D, B4-T | Static alternatives minimizing expected duplicate or total DATA traffic within the screen. Stage 20B calls B4-D B4 |
| B5-R, B5-T | Guarded risk controller and secondary total-DATA ablation |

The controller knows current statistics. It assesses every 50 events for activation five events later. Guarding a safe incumbent delays return to all channels. Even an emergency request must wait. Receiver delivery and sender confirmation are distinct. See [equations, tie breaks and functions](docs/MODEL_AND_NOTATION.md).

### What the evidence supports

* **Static.** With both sources and $H=50$, the common Markov screen passes 65,458 of 65,536 starts under B3 and 56,288 under B0. These are overlapping windows. The held primary risk averages are 17.55 and 32.85 per million respectively. The specially selected disagreement cases answer a diagnostic question only.
* **Chronological.** Across 32 paired histories, B5-R's conditional risk is 9.06, 6.28 and 5.30 per million in S0, S1 and S2. Its observed misses total five. The fast-profile comparison with B2-A includes zero. Fewer changes come with delayed restoration.
* **Audio.** For four real excerpts, expected normalized waveform error against clean LC3 falls by 81.61–90.94% relative to B0. Only 3 of 12 pointwise paired intervals against B2-A exclude zero. B5-R has a slightly **higher** modeled adjacent-pair count in every profile. All observed losses were isolated.

![Paired error contrasts with B2-A](results/reference/figures/audio_02.png)

The RF evidence is synthetic. Separate earlier NIST measurements are supplementary. The study does not establish audible improvement, sustained-burst protection, energy savings or device performance. Read [limitations](docs/LIMITATIONS.md) before reusing figures.

## 5. Find the evidence

```text
Paper_01_AFH/
├── notebooks/                 frozen 00–06 and transport studies 07–09
├── src/afh/                   radio, scoring, controller, audio and analysis helpers
├── configs/                   locked study inputs and run modes
├── data/                      provenance, excerpts, WLAN guide and fixtures
├── results/stage23/           robustness tables, figure, plan and schedule locks
├── results/stage24_25/        calibration, replay, paired comparisons and two figures
├── results/stage26/           matched persistence, calibration and paired estimates
├── results/reference/
│   ├── audio/                 encoded packets, clean, controlled and received audio
│   ├── tables/                47 compact original CSVs
│   ├── figures/               plotted CSV, SVG, PDF and PNG, plus figure index
│   └── manifests/             hashes, lineage, timings and discrepancies
├── scripts/                   offline verification, execution and explicit retrieval
├── tests/                     unit, integration and full parity checks
├── docs/                      notation, catalog, data dictionary and validation
├── CITATION.cff
├── requirements.txt
└── pyproject.toml
```

[Data guide](data/README.md) · [Data dictionary](docs/DATA_DICTIONARY.md) · [Source register](data/sources.csv) · [Trace instructions](data/wifi/README.md) · [Reference hashes](results/reference/manifests/checksums.sha256) · [Migration and lineage](docs/MIGRATION.md)

## 6. Credit and reuse

Cite **Majid Moradikia**, the working title above, software version 1.0.0 and the reviewed commit. [CITATION.cff](CITATION.cff) describes unpublished software. No software license has been adopted. Third-party recordings and the codec retain the terms and notices in [Attribution](docs/ATTRIBUTION.md). Keep this review private. The portfolio [landing page](../README.md) describes the separate directory convention for future papers.
