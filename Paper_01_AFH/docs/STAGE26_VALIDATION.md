# Stage 26 · Validation and reproduction

[Study design](STAGE26.md) · [Numerical results](STAGE26_RESULTS.md) · [Protocol](../scripts/stage26/protocol.json) · [Plan with input hashes](../results/stage26/plan.json) · [Validation record](../results/stage26/validation.json) · [SHA-256 manifest](STAGE26_SHA256SUMS.txt)

**The preliminary checks, smoke run, full study and independent statistical reconstruction passed.** The saved study contains 4,032 new policy sessions and 2,016 nominal policy sessions from Stage 24. Repeating an analysis on the same seed does not add independent evidence.

## Starting point and checks before the full run

The review branch starts from `eccad4e37e3e34a591662585f13245f5659c53ca` in a separate checkout. The manuscript revision `0378e617b8e7fed6ce7990e8a14bb90182c5481c` is an ancestor. Only the repository-level README changed between those revisions. The previously verified experiments, publication files and notebooks 00–08 remain intact.

The Windows run used CPython 3.12.10 with all 106 pinned versions from [requirements.txt](../requirements.txt), including NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and Matplotlib 3.10.8. The checkout's `src` took precedence over an existing editable installation. A single worker, one thread per numerical library and one persistence level of physical paths in memory at a time kept the run within available memory.

| Check, in execution order | Observed result |
|---|---|
| Dependencies and original reference | No broken dependencies. All 166 hashes and 87 numerical gates passed. |
| Earlier tests | 5 Stage 23, 3 policy, 5 traffic and 4 Erlang checks passed. |
| Earlier result checks | Stage 23 full table and pairing checks passed. The Stage 24/25 checker verified 42 schedule hashes, 1,344 traces and 21 paired estimates with intervals. |
| Input integrity | The Stage 23 and Stage 24/25 manifests and listed files matched. The plan records 79 input hashes and hashes for seven Stage 26 scripts and the protocol. |
| [Six new tests](../scripts/stage26/test26.py) | Passed in 6.14 s. Tests cover archive selection, separate identifiers and starts, blocking delivery calls during calibration, nominal operating costs, persistence propagation, shared draws, factor tie rules, map activation, corrupted schedules and existing output protection. |
| Smoke test | One link, two histories, three settings and three policies. Seed 26012610 produced 18 fresh rows, six paths, 108,000 policy payload positions and 1,016 map changes in 12.047 s of runner time. The separate checker passed. |

The [adapter](../scripts/stage26/study26.py) supplies the persistence argument omitted by the nominal calibration helper. It calls the original schedule and expansion functions for just the three required policies. The existing nominal schedule wrapper would also generate B2-U. All inherited models, thresholds for B2-A and B5-R, activation rules and risk calculations remain unchanged.

## Full run and provenance

The [runner](../scripts/stage26/run26.py) first checked the completed smoke package. Its full seed was 25012411. The following times are cumulative, rounded from the first Windows run. The runner logs each cell. In a fresh run the compressed decisions and active maps for all 63 cells stay under `work/` alongside the export files.

| Elapsed | Milestone |
|---:|---|
| 39.0 s | Completed 0.25 ms calibration, factor 1.00 |
| 74.0 s | Completed 2 ms calibration, factor 0.40 |
| 109.1 s | Completed 8 ms calibration, factor 0.29 |
| 214.5 s | Finished the last of 63 held schedule cells before drawing paths |
| 234.5 s | Completed 0.25 ms replay |
| 236.0 s | Verified and joined the Stage 24 anchor |
| 258.3 s | Completed 8 ms replay |
| 261.828 s | Recorded tables, audit, plots and hashes in the [completion record](../results/stage26/completed.json) |
| 269.24 s | Full command returned successfully, including startup and final verification |

The [replay lock](../results/stage26/replay_lock.json) binds the plan, calibration, frozen factors and schedule hashes. The calibration SHA-256 was `0f1576d240624738645adc3c394b93026a7922aca29a1c90a63d29e5ea5e513a`. The runner checked all four hashes after replay. No held loss or held cost data entered selection.

- **Anchor.** All 100 nominal costs matched exactly. The calibration target was 0.5053348214285713. All 35 original fields of all 2,016 archived rows matched exactly after sorting by the session key. Shared numeric summary and paired fields matched Stage 24 within relative tolerance `1e-13` and absolute tolerance `1e-14`. The nominal estimate was −0.652046 [−1.497686, +0.193594] per million.
- **Schedules.** All 126 B2-A/B5-R link digests across the three settings matched Stage 23. All 2,016 nominal session digests matched Stage 24. The first five events used the full map. Every activation and actual change count agreed with the decisions, including the partial final window. Across the 6,048 policy sessions there were 309,922 actual changes.
- **Pairing.** The checks covered 96 distinct external paths, 32 distinct collocated paths and 32 sets of packet uniforms. Each history reused its collocated process and uniforms across persistence settings. Every session joined to its path and exposure hashes. At 0.25 ms B2-A and B2-M shared the same schedule at every link and history.
- **Accounting.** The checker found 672 unique sessions in each of nine setting-policy combinations, 6,000 payloads and 119 complete windows per session. This gives 36,288,000 policy payload positions, including 24,192,000 new positions. No smoke rows entered the full data. All session and traffic metrics were finite.
- **Statistics.** The [main checker](../scripts/stage26/check26.py) rebuilt seven reporting tables. The [independent checker](../scripts/stage26/independent26.py) read the CSVs without importing the project or the report generator. It reconstructed factors, pairing, counts, means, intervals, adverse links and adjusted probabilities. Maximum absolute discrepancies were 1.78 × 10⁻¹⁵ for paired interval endpoints, 1.06 × 10⁻¹⁵ for adjusted p-values and 4.45 × 10⁻¹⁶ for long-minus-short estimates and limits. Its optional JSON report contains the link-specific intervals.
- **Presentation.** The first notebook execution took 22.899 s. Review found that rounding to six decimals displayed two very small p-values as zero. [Notebook 09](../notebooks/09_Matched_Persistence.ipynb) now formats probabilities to six significant digits. The final execution took 31.702 s. All five code cells ran in order with ten outputs including six HTML tables and one PNG. Schema validation, saved-output checks and both small p-value displays passed. The 2,577 × 1,699 notebook image matched the exported 360 dpi PNG byte for byte. The 7.16 × 4.72 inch vector PDF was rendered and inspected at two-column width.
- **Export.** The 18 top-level files from the first full run form [results/stage26](../results/stage26/). The verified package excludes local working arrays and smoke outputs. Both checkers passed again on the exported files. The original 166 hashes and 87 numerical gates still passed.

### Deterministic rerun

A second smoke run (7.313 s) and full run (284.203 s) used fresh folders with the same protocol and seeds. **All 15 scientific and validation files in each run were byte-identical to their first-run counterparts.** These were all ten CSVs, both figure formats, `frozen_factors.json`, `schedule_lock.json` and `validation.json`. The parsed plans also agreed after excluding the timed smoke-receipt hash. No duplicate observations were added.

### Physical path diagnostics

The means over 32 histories track the prescribed external occupancy of 0.10 and the lag correlation $e^{-1000/\tau}$ with $\tau$ in microseconds. The collocated source had occupancy 0.09974 and sampled lag correlation 0.60603 for all three settings. These are diagnostics on shared trajectories. The [traffic CSV](../results/stage26/traffic.csv) keeps all per-history values and hashes.

| External ms | Mean occupancy | Theoretical 1 ms correlation | Mean sampled correlation |
|---:|---:|---:|---:|
| 0.25 | 0.10015 | 0.01832 | 0.01919 |
| 2 | 0.09999 | 0.60653 | 0.60780 |
| 8 | 0.10048 | 0.88250 | 0.88339 |

## Reproduce from PowerShell

Start in `Paper_01_AFH` with the [pinned environment](REPRODUCIBILITY.md#1-environment) activated. The committed inputs suffice. Keep Python assertions enabled. Stop on any nonzero exit. The helper below stops the sequence on a failed Python command.

```powershell
$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = (Resolve-Path -LiteralPath src).Path
$env:PYTHONOPTIMIZE = $null
$env:PAPER01_STAGE26_DIR = $null
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
function Invoke-Stage26Python {
    python -B @args
    if ($LASTEXITCODE -ne 0) { throw 'Stage 26 command failed' }
}
```

### Check the saved study and rebuild the notebook figure

The manifest covers the three study documents, scripts, protocol, executed notebook and all 18 outputs. It excludes itself and the four navigation files. Paths are relative to the paper directory.

```powershell
$entries = Get-Content -LiteralPath docs/STAGE26_SHA256SUMS.txt
if ($entries.Count -ne 30) { throw 'Incomplete manifest' }
foreach ($line in $entries) {
    $expected, $file = $line -split '  ', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $expected) {
        throw "Changed file $file"
    }
}
Invoke-Stage26Python scripts/stage26/check26.py results/stage26 --mode full
Invoke-Stage26Python scripts/stage26/independent26.py results/stage26
$run = 'results/generated/s26-' + [guid]::NewGuid().ToString('N').Substring(0,8)
Invoke-Stage26Python scripts/execute_notebooks.py notebooks/09_Matched_Persistence.ipynb --cwd . --python-path src --mode reference --output-dir "$run-book" --require-png
Invoke-Stage26Python scripts/execute_notebooks.py "$run-book/09_Matched_Persistence.ipynb" --check-only --mode reference --require-png
```

### Replay in fresh directories

Run the environment block first. The smoke and full commands refuse existing output directories. Each full run verifies its own smoke receipt. The optional independent JSON goes outside the output directory.

```powershell
Invoke-Stage26Python -m pip check
Invoke-Stage26Python scripts/verify_results.py --mode reference
Invoke-Stage26Python -m pytest -q tests/test_stage23.py
Invoke-Stage26Python scripts/stage24_25/test_policy.py
Invoke-Stage26Python scripts/stage24_25/test_traffic.py
Invoke-Stage26Python scripts/stage24_25/test_erlang.py
Invoke-Stage26Python scripts/stage23/check23.py results/stage23 --mode full
Invoke-Stage26Python scripts/check_stage24_25.py results/stage24_25
Invoke-Stage26Python -m pytest -q scripts/stage26/test26.py
$run = 'results/generated/s26-' + [guid]::NewGuid().ToString('N').Substring(0,8)
Invoke-Stage26Python -u scripts/stage26/run26.py --mode smoke --out "$run-smoke"
Invoke-Stage26Python scripts/stage26/check26.py "$run-smoke" --mode smoke
Invoke-Stage26Python -u scripts/stage26/run26.py --mode full --smoke "$run-smoke" --out "$run-full"
Invoke-Stage26Python scripts/stage26/check26.py "$run-full" --mode full
Invoke-Stage26Python scripts/stage26/independent26.py "$run-full" "$run-audit.json"
Invoke-Stage26Python scripts/verify_results.py --mode reference
```

Compare numerical tables, figure files, decisions and validation with the saved run on the same platform. `completed.json` records elapsed time. The full plan references the timed smoke receipt, and the replay lock includes the plan hash. Those three metadata files can differ across runs. Preserve new folders and investigate any discrepancies before interpreting results.

```powershell
$outputs = Get-ChildItem -LiteralPath results/stage26 -File | Where-Object {
    $_.Name -notin 'completed.json', 'plan.json', 'replay_lock.json'
}
if ($outputs.Count -ne 15) { throw 'Incomplete output set' }
foreach ($item in $outputs) {
    $trial = Join-Path "$run-full" $item.Name
    if ((Get-FileHash -LiteralPath $item.FullName).Hash -ne (Get-FileHash -LiteralPath $trial).Hash) {
        throw "Inspect discrepancy in $($item.Name)"
    }
}
```
