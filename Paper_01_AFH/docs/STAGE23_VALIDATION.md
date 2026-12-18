# Stage 23 verification · 18 December 2026

**Passed on Windows x64.** All 96 settings and all 32 paired histories per setting were retained. [Scientific results](STAGE23_RESULTS.md) · [Protocol](../scripts/stage23/protocol23.json) · [Stage 23 manifest](../results/stage23/SHA256SUMS.txt)

## Provenance and isolation

The private branch `paper01/stage23-robustness` starts at [reviewed v1.0.0](https://github.com/majid-moradikia/Wireless_Research/commit/e50c036de1d36d10fa1fbd8730b45833dc0fbc15). The source package SHA-256 was `daa6b2d1ddd569cbc3f77d43f6e8d20eba782b733998691f52810cec025b476b`. ZIP CRC and all 11 listed hashes passed. Nine study files were installed. The supplied model, code, tests, protocol, calibration, seeds, design and tolerances were used unchanged. Notebook 07 gained execution outputs and kernel metadata. Its cell sources are identical to the handoff.

The [plan lock](../results/stage23/plan_lock.json) matches the complete record before adding row count, elapsed time and table hashes. It identifies the 18 code and protocol files and the five fixed inputs. The [schedule lock](../results/stage23/schedule_lock.json) records three ordered traces per case. The [completion record](../results/stage23/completed.json) verifies all ten full-run CSVs. The separate Stage 23 manifest covers 26 study files relative to the paper directory, excluding itself and navigation files. The 00–06 notebooks, original reference, checksums, data, configs and package sources are unchanged.

## Environment and execution

The host ran Windows 11 x64 build 26300 and CPython 3.12.10 with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8, pytest 9.2.0, nbclient 0.11.0, nbformat 5.11.1, nbconvert 7.18.0 and ipykernel 7.4.0. The pinned environment passed `python -m pip check`. Python assertions were enabled. The tested environment had an editable installation of the original checkout. Selecting this checkout's `src` explicitly for scripts and the clean notebook kernel avoided importing from the older checkout. The source location was verified.

Run in **Paper_01_AFH** with the environment in the [setup guide](REPRODUCIBILITY.md). These are the reproduction commands with the environment interpreter written as `python`. Use unused generated directories and stop on a nonzero exit. The original five-driver workload and original audio campaign are separate. The study needs no historical ZIPs, raw captures or codec.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PAPER01_STAGE23_DIR = $null
python -B -c "import sys,afh; from pathlib import Path; print(sys.executable,afh.__file__); assert __debug__ and Path(afh.__file__).resolve().is_relative_to(Path('src').resolve())"
python -B scripts/verify_results.py --mode reference
python -B scripts/verify_results.py --mode quick
python -B scripts/stage23/analysis23.py
python -B -m pytest -q tests/test_stage23.py
python -B -u scripts/stage23/run23.py --mode anchor --out results/generated/s23-a
python -B scripts/stage23/check23.py results/generated/s23-a --mode anchor
python -B -u scripts/stage23/run23.py --mode smoke --out results/generated/s23-s
python -B scripts/stage23/check23.py results/generated/s23-s --mode smoke
python -B -u scripts/stage23/run23.py --mode full --anchor results/generated/s23-a --out results/generated/s23-f
python -B scripts/stage23/check23.py results/generated/s23-f --mode full
python -B scripts/stage23/plot23.py results/generated/s23-f
python -B scripts/stage23/check23.py results/stage23 --mode full
python -B scripts/execute_notebooks.py notebooks/07_Robustness.ipynb --cwd . --python-path src --mode reference --output-dir results/generated/s23-book --require-png
python -B scripts/execute_notebooks.py results/generated/s23-book/07_Robustness.ipynb --check-only --mode reference --require-png
python -B -m pytest -q -rs --durations=5
```

The first reference check passed 166 file hashes and 87 numerical gates. Quick reproduced 50 events and 38 maps. Synthetic pairing tests and all five [Stage 23 tests](../tests/test_stage23.py) passed in 16.45 s for the pytest command. The combined test suite ran separately during schedule generation and passed **43 tests, 0 skipped, 0 failed** in 76.53 s. Only that suite used the previously verified optional LC3 directory and existing historical full results for the two v1 integration checks. Set `PAPER01_LC3_DIR` and `PAPER01_FULL_ROOT` as described in the setup guide to include them. No historical campaign was rerun.

| Mode | Master seed | Settings × histories × policies | Rows | Runner time (s) | Runner and verifier exit |
|---|---:|---:|---:|---:|---|
| Anchor | 20261218 | 1 × 32 × 3 | 96 | 7.109 | 0 / 0 |
| Smoke | 23012026 | 2 × 2 × 3 | 12 | 12.531 | 0 / 0 |
| Evaluation | 23012027 | 96 × 32 × 3 | 9,216 | 336.937 | 0 / 0 |

Elapsed time varies with hardware and other processes. The complete run computed all schedules and wrote their hashes before starting held replay. It retained the raw local traces outside the commit. Only ten numerical tables, three locks or completion records and two figure files were transferred, all byte-identical. The copied folder passed the full verifier. Replays can change elapsed time in the completion record. Source or input drift requires investigation before comparison.

## Regression checks

The 32-history S0 regression exactly matched all three archived active-map hashes, integer counts and sampled misses. Session risk, DATA, duplicate metrics, mean enabled count and common-pass fraction passed relative tolerance $5\times10^{-12}$ and absolute tolerance $10^{-15}$.

| Policy | Conditional misses per million | Sampled misses over 192,000 payloads |
|---|---:|---:|
| B0 | 72.867120 | 15 |
| B2-A | 18.477667 | 6 |
| B5-R | 9.058525 | 2 |

The original common Markov screen reproduced 62,640 B2 and 65,458 B3 passes over 65,536 circular starts. Of 2,818 additional passes, 2,792 were full versus reduced and 26 used different exclusions. With exactly 36 channels the counts were 65,341 and 65,434, a gap of 93. The smoke check used two distinct histories at the shortest and longest persistence levels. Neither check contributes to inference.

## Radio and chronology

[Traffic measurements](../results/stage23/23_traffic.csv) below average the 32 path summaries equally. The order is theoretical / observed. Dwell times use complete interior holds and are in milliseconds. Correlation uses states sampled 1 ms apart. The collocated source is shared across the three external settings. Observed occupancies were never forced to the theoretical value.

| Source and correlation time | Busy (%) | Mean ON (ms) | Mean OFF (ms) | 1 ms lag correlation |
|---|---:|---:|---:|---:|
| External 0.25 ms | 10 / 10.0116 | 0.278 / 0.279 | 2.500 / 2.503 | 0.01832 / 0.01909 |
| External 2 ms | 10 / 10.0059 | 2.222 / 2.232 | 20.000 / 20.075 | 0.60653 / 0.60848 |
| External 8 ms | 10 / 10.0044 | 8.889 / 8.927 | 80.000 / 80.278 | 0.88250 / 0.88299 |
| Collocated 2 ms | 10 / 10.0120 | 2.222 / 2.224 | 20.000 / 19.992 | 0.60653 / 0.60636 |

All 96 external paths were distinct. Each history retained the same collocated path and same absolute-index DATA, ACK and recognition uniforms across all conditions. The simulation passes each common draw plane to all three policies only after their schedules are fixed. The policy selection function receives projected risk and current state, without held radio draws. The nominal calibration reproduced all eight source/endpoint arrays exactly. At the other times the four collocated arrays stayed identical. Both packet directions had 12 distinct recalibrated marginal vectors. The [444 radio entries](../results/stage23/23_radio.csv) matched the two-path gain normalized by $1+0.78^2$ within $3.56\times10^{-15}$.

A separate first-window check used scalar CSA #2 and the original kernel for all 38 maps at each setting's first activation, history 0. Both forecast models produced 96 distinct risk vectors. All 192 adaptive choices matched. The complete audit verified 288 trace hashes, 55,296,000 active policy frames, 273,354 changes and 1,096,704 complete post-activation windows across three policies. Each 60 s history has 120 decisions and 119 complete windows per policy.

**Scalar challenge selected before evaluation.** For 0x8E46, phase index 1, 2 ms and history 31, the audit checked 228,190 scalar map-event tuples and 4,560 forecasts per model against the original state recursion. B5-R requested a full return at event 1,900 while row 7 excluded channel 30. Row 7 remained through 1,904. At 1,905, counter 65,393, all 37 channels became active with hops 33, 13, 30, 12. At events 2,047 and 2,048 the counter wrapped from 65,535 to 0 and hops changed from 4, 28, 13, 27 to 25, 13, 30, 13. Direct overlap error was zero. Maximum explicit probability-tree error over 21 checks was $2.67\times10^{-15}$ or less. Session risk differences were below $4.3\times10^{-18}$ and sampled outcomes agreed exactly.

## Independent statistical and notebook checks

The independent table audit verified the ten hashes, natural keys, 96 link estimates, 288 history blocks, nine summaries, 96 interaction blocks, three interaction summaries and 12,288 map contributions. It recomputed paired differences before averaging within each history. Maximum absolute difference in paired means and interval endpoints was $7.11\times10^{-15}$ misses per million. The four map contributions reconstructed all 3,072 paired sessions within $6.83\times10^{-12}$ misses per million. Tied and adverse observations were retained.

[Notebook 07](../notebooks/07_Robustness.ipynb) executed with the directory override unset in 20.555 s. Six code cells, six Markdown cells, eight outputs, four HTML tables and the two-panel embedded image passed the saved-output audit. The figure was inspected at its intended 7.16-inch width. All points and interval endpoints lie inside the axes. [SVG](../results/stage23/23_robustness.svg) and [450 dpi PNG](../results/stage23/23_robustness.png) show identical comparisons. Only that SVG has a new file-specific Git whitespace rule for Matplotlib path separators. The local kernel emitted a loopback transport warning. No external notebook server was started.

The supplementary scalar, forecast and statistical audit scripts and their JSON records accompany the private review ZIP. No parameters were retuned. No audio, manuscript or hardware study was added.
