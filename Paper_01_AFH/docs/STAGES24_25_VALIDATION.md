# Stages 24 and 25 · Windows verification

[Study guide](STAGES24_25.md) · [Scientific interpretation](STAGES24_25_RESULTS.md) · [Study SHA-256 list](STAGES24_25_SHA256SUMS.txt) · [Executed notebook](../notebooks/08_Threshold_and_Mismatch.ipynb)

## Inputs and isolation

The Windows run used [Stage 23 commit 41f2cc1](https://github.com/majid-moradikia/Wireless_Research/commit/41f2cc1558e1027b204266f0dec77bb5a5ad22f2) on a new clone and branch `paper01/stage24-25-review`. The input ZIP SHA-256 was `69d7da06b21fada16cb9542921edae9f8d2f41a2b89040af9422d3fa58cd1b42`. The ZIP member safety and CRC checks and all 32 listed hashes passed. All 14 study files matched before execution. The comparison directory stayed outside the checkout. Only its integrity hashes were checked before completion of the Windows study.

No input, seed, model, controller, code or tolerance was changed. The supplied notebook acquired execution metadata and outputs. The original eight notebooks and prior results remain frozen. The Stage 23 manifest digest `cd96bb0d72ec6965530f9f6cbdaa0cfb9bbfe4c29548ba11d5b4b7c8f9bea584` and its 26 entries matched. The [full plan](../results/stage24_25/plan.json) records the ten experiment modules and protocol. The broader study hash list also covers the [standalone checker](../scripts/check_stage24_25.py).

## Environment and commands

Windows 11 x64 build 26300 ran CPython 3.12.10, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8, pytest 9.2.0, JupyterLab 4.7.0, ipykernel 7.4.0, nbclient 0.11.0, nbformat 5.11.1 and nbconvert 7.18.0. The existing research environment matched all 106 applicable [pins](../requirements.txt) and passed `pip check`. The explicit `src` path selected this checkout in the interpreter and notebook kernel. Assertions were enabled. One worker was selected because available memory was under 1 GiB at setup. This changes execution concurrency only.

Use the [Windows setup](REPRODUCIBILITY.md) and run from `Paper_01_AFH`. The commands below use `python` for the chosen environment's absolute interpreter path. Stop on any nonzero exit and choose unused generated directories for a repeat.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:MPLBACKEND = "Agg"
$env:PAPER01_STAGE2425_DIR = $null
python -B -c "import sys,afh; from pathlib import Path; print(sys.executable,afh.__file__); assert __debug__ and Path(afh.__file__).resolve().is_relative_to(Path('src').resolve())"
python -B -m pip check
python -B scripts/verify_results.py --mode reference
python -B -m pytest -q tests/test_stage23.py
python -B scripts/stage24_25/test_policy.py
python -B scripts/stage24_25/test_traffic.py
python -B scripts/stage24_25/test_erlang.py
python -B -u scripts/stage24_25/run.py --mode smoke --out results/generated/s2425-s1 --jobs 1
python -B -u scripts/stage24_25/run.py --mode full --smoke results/generated/s2425-s1 --out results/generated/s2425-f1 --jobs 1
python -B scripts/check_stage24_25.py results/generated/s2425-f1
```

For an optional cross-platform comparison, set `$ref` to the separate, extracted reference directory **after** the full study and standalone checker pass. The next command reads both runs. The shipped study is reproducible without this comparison.

```powershell
python -B scripts/check_stage24_25.py results/generated/s2425-f1 --compare $ref
```

For the archived Windows run, all 16 local files were copied into a fresh `results/stage24_25` and compared byte for byte. For ordinary verification, keep the saved files intact. Check the existing package and execute the reader from it.

```powershell
python -B scripts/check_stage24_25.py results/stage24_25
python -B scripts/execute_notebooks.py notebooks/08_Threshold_and_Mismatch.ipynb --cwd . --python-path src --mode reference --output-dir results/generated/s2425-book1 --require-png
python -B scripts/execute_notebooks.py results/generated/s2425-book1/08_Threshold_and_Mismatch.ipynb --check-only --mode reference --require-png
python -B scripts/execute_notebooks.py notebooks/08_Threshold_and_Mismatch.ipynb --check-only --mode reference --require-png
python -B scripts/verify_results.py --mode reference
```

## Tests and chronology

- The original reference check passed all 166 archived hashes and 87 numerical gates. The five Stage 23 regression tests passed. No historical audio experiments were rerun.
- Three [policy tests](../scripts/stage24_25/test_policy.py) covered scalar replay, boundary ties, restoration, fallback, counter wrap, activation and factor selection. Five [traffic tests](../scripts/stage24_25/test_traffic.py) checked archived path hashes, paired sources, gating and a separate packet probability tree. Four [Erlang tests](../scripts/stage24_25/test_erlang.py) checked transition mass, endpoint atoms, moments, Laplace transforms, bounds and convergence across all four phases. All passed.
- Both runners regenerated the two archived [schedule digests](../results/stage24_25/anchor.json) and replayed 64 original Stage 23 sessions at the original link with seed 23012027. Integer counts matched exactly. Risk, costs, time on 36 channels and pass fractions met the original relative and absolute tolerances of $5\times 10^{-12}$ and $10^{-15}$.
- Smoke seed 25012410 used one link and two histories, producing exactly 62 rows in 24.8 s. The full runner checked the smoke hashes, then started a fresh calibration and evaluation with seed 25012411. The 100-factor sweep used disjoint identifiers and initial counters offset by 1,024. The [factor record](../results/stage24_25/factor.json) was hashed before the first evaluation and checked again afterwards.
- The full runner completed 21 links in order in 408.7 s. Four nominal policies and three in each of nine other cases give $21\times32\times(4+9\times3)=20{,}832$ [policy sessions](../results/stage24_25/sessions.csv). The [completion record](../results/stage24_25/completed.json) verified all 15 other files. The original reference check passed again after the notebook was installed.

## Chronology, paths and accounting

The [schedule builder](../scripts/stage24_25/evaluate.py) uses forecasts and the observed gate at assessment $n$ or $\max(0,n-50)$. No packet uniforms or held reception outcomes enter a decision. Five initial events stay on the full map. A proposal at $n$ becomes active at $n+5$. The 119 complete 50-event windows omit startup and the last 45 events. All 6,000 payloads count toward risk and time on 36 channels. All 120 assessments count toward operating costs.

The standalone audit regenerated the 42 original nominal schedule digests and checked all 1,344 B2-A and B5-R traces against them. The full runner checked changes, fallback, holds, reduced-channel exposure and common pass rates against Stage 23. The three shared policies used identical schedules in nominal and Erlang-2 cases for every key. Controllers saw the original exponential law in both cases. Only the second case used the [three-state evaluator](../scripts/stage24_25/erlang.py) and stationary Erlang-2 busy periods.

The 128 [traffic records](../results/stage24_25/traffic.csv) comprise four path types for each of 32 histories. Within history, all four types shared one collocated path hash and one hash for the three packet draw planes. Each set had 32 distinct hashes between histories. The nominal and switching cases shared the underlying external path. The switching pattern masks both processes without restarting them. The external gate is open 90 of every 200 events, the collocated gate 86 of 200. Six histories had an external gate transition strictly between assessment and activation, at offsets 1 through 4. The source means below use unmasked activity and complete dwell times. A lag of 1 ms uses a 1 ms sampling grid.

| Source | Observed busy (%) | Mean ON / OFF (ms) | 1 ms correlation, theory / observed |
|---|---:|---:|---:|
| External nominal and S2 | 9.9988 | 2.229 / 20.063 | 0.60653 / 0.60780 |
| External Erlang-2 | 9.9638 | 2.222 / 20.075 | 0.55505 / 0.55486 |
| External known high load | 25.0382 | 2.669 / 7.992 | 0.60653 / 0.60628 |
| Collocated, all cases | 9.9741 | 2.217 / 20.013 | 0.60653 / 0.60603 |

External interference affects DATA and ACK. The collocated source affects the return path only. The sampled accounting identity was exact in every row. For example, nominal B5-R had 1,589 unconfirmed payloads, comprising 1,554 already received and 35 missed. The maximum absolute error in the corresponding probability identity was $1.39\times10^{-17}$.

## Reading the saved records

The following selected fields trace one example through the local output. Values are rounded for display. The CSVs retain round-trip precision.

| File | Selected record |
|---|---|
| `calibration.csv` | At 0.40, fraction on 36 channels 0.50555804 and 52.452381 changes/min |
| `factor.json` | B2-M 0.40 and B2-U 0.41 across 21 calibration links |
| `traffic.csv` | Nominal history 0, external occupancy 0.09911534 and collocated occupancy 0.10355269 |
| `sessions.csv` | Nominal identifier 1, phase 1, history 0, B2-M risk 1.843263 per million and 0 sampled misses |
| `summary.csv` | Across 672 nominal B2-M sessions, risk 9.155345 per million and 37 sampled misses |
| `paired.csv` | Nominal B5-R minus B2-M, −0.652046 per million with limits −1.497686 and +0.193594 |

The [reader](../notebooks/08_Threshold_and_Mismatch.ipynb) reconstructs the primary estimate from matched sessions. With `sessions` loaded using round-trip precision, the reduction is

```python
wide = sessions.loc[sessions["case"].eq("nominal")].pivot(
    index=["j", "uid", "phase"], columns="policy", values="risk_ppm")
delta = wide["B5-R"] - wide["B2-M"]
history = delta.groupby(level="j").mean()
```

## Independent checks before comparison

The [standalone audit](../scripts/check_stage24_25.py) checked all 21 paired mean differences and intervals. An additional audit in the private review ZIP reconstructed the 31 policy summaries, 441 link rows, 672 history rows and 21 contrasts from the Windows CSVs without importing the project. It reselected the factors from calibration costs alone, checked reception accounting and recomputed the two-sided probabilities, Holm adjustment, link signs and leave-one-history-out estimates. It used the incomplete beta function for Student probabilities. The largest discrepancy over paired mean and interval fields was $1.78\times10^{-15}$. The largest difference in adjusted p-values was $2.78\times10^{-16}$.

The prescribed tolerances passed on the evaluation set. The B5-R minus B2-M time difference was −0.002356 percentage points, within ±1 point. B5-R minus B2-U was +0.339286 changes per minute, within ±1. The original B2-A met neither margin. No factors were revised.

## Comparison after Windows completion

Only after the local run and audits passed did the comparison run enter the workflow. The comparison used CPython 3.12.16, versus 3.12.10 locally. The recorded NumPy, SciPy and pandas versions agreed. The code hashes, plan settings, anchor and factor values matched. The supplied six-table comparison passed unchanged at relative and absolute tolerances of $10^{-8}$. A second check included the two detailed tables. Row keys and order, all 20,832 schedule digests, every sampled miss count, all 31 sampled totals and every traffic hash matched. Both runs used the same seeds and contribute a **single** set of 32 histories.

| Table | Rows | Upper bound on largest absolute numerical difference |
|---|---:|---:|
| [Calibration](../results/stage24_25/calibration.csv) | 100 | 0 |
| [Held model curve](../results/stage24_25/curve.csv) | 100 | 3.56 × 10⁻¹⁵ |
| [Link differences](../results/stage24_25/cells.csv) | 441 | 2.85 × 10⁻¹⁴ |
| [History differences](../results/stage24_25/blocks.csv) | 672 | 2.85 × 10⁻¹⁴ |
| [Paired estimates](../results/stage24_25/paired.csv) | 21 | 2.85 × 10⁻¹⁴ |
| [Policy summaries](../results/stage24_25/summary.csv) | 31 | 4.27 × 10⁻¹⁴ |
| [Sessions](../results/stage24_25/sessions.csv) | 20,832 | 2.55 × 10⁻¹¹ |
| [Traffic](../results/stage24_25/traffic.csv) | 128 | 0 |

Nonzero entries are upper bounds rounded upward. The largest session difference occurred in `max_held_ppm`. Session `risk_ppm` differed by at most $3.42\times10^{-13}$ and the paired risk difference column by at most $1.78\times10^{-15}$. Differences are consistent with floating-point rounding. The saved Windows files retain their original line endings and hashes.

## Notebook and figure review

Notebook 08 executed from the saved folder in a fresh local kernel in 19.372 s. Validation confirmed identical cell source, six Markdown cells, five code cells in order, eight outputs, three HTML tables and two embedded PNGs byte-identical to the local figures. Both the temporary and installed copies passed the saved-output audit. The kernel reported its local unencrypted TCP transport warning. No remote notebook service was used.

The 360 dpi PNGs measured 2,577 × 1,854 and 2,577 × 1,425 pixels. Their decoded pixels matched the comparison run exactly, despite different file bytes. Both one-page PDFs have 7.16-inch width. They differed in embedded TrueType font data and signed-zero formatting of marker coordinates. Their main drawing streams were identical and both 140 dpi Poppler renders had zero differing pixels. Inspection confirmed readable labels and units, the correct subtraction direction and uncropped intervals. The phase-error row compresses the other risk intervals in the shared panel. The [numerical table](STAGES24_25_RESULTS.md) gives exact signs and adjusted results.
