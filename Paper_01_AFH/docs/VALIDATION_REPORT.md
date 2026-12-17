# Paper 01 validation report

**17 December 2026 · Private review v1.0.0 · Majid Moradikia**

**Scientific reproduction passed on Windows x64.** All five original numerical workloads ran in fresh folders. The package independently reconstructed the event scores, static selections, chronological decisions and expected audio-error intervals. All 38 tests passed with native and full-data checks enabled. The release remains local pending author review. This report describes simulation evidence only.

## 1. Scope and evidence

| Operation | Result | Trace |
|---|---|---|
| Read-only baseline | 1,036 source and backup files matched by SHA-256 before and after the work. The private revision 60 decision record was verified separately | Private inventory retained outside Git |
| Input verification | r38 CRC and 265 manifest entries. Five v1 ZIPs, 439,972,476 bytes and 936 members, including manifests, verified against the extracted originals. Three supplementary WLAN profiles passed size, hash, gzip and row-count checks | [Archive inventory](../results/reference/manifests/archives.csv), [source register](../data/sources.csv), [lineage](MIGRATION.md) |
| Numerical replay | All five drivers and their original checks returned zero. All 35 selected CSV comparisons passed | [Execution log](../results/reference/manifests/execution.csv), [selected PASS records without machine paths](../results/reference/manifests/audit_log.txt) |
| Raw comparisons | 321 byte-identical outputs and four CSVs with identical scientific fields. All NPZ, NPY and WAV results in the comparison matched byte for byte | [Per-file hash differences](../results/reference/manifests/parity.csv) |
| Refactored code | No selection, feasibility, decision or active-map mismatches. Maximum event score error 0 | [Package parity](../results/reference/manifests/parity.json), [kernel checks](../results/reference/manifests/kernel_checks.csv) |
| Acceptance | 87 current gates passed on the retained tables and again on the full suite. The independent source audit also contains 95 checks | [Computed comparisons and tolerances](../results/reference/manifests/acceptance.csv), [source audit](../results/reference/manifests/reference_checks.csv) |
| Quick example | A 50-event radio replay and one 38-map comparison passed in 5.49 s | [Run record](../results/reference/manifests/quick_run.json) |
| Reference rendering | Hash validation and ten exhibits in 20.89 s. All ten plotted CSVs and ten PNGs matched byte for byte between reference and full-run exports | [Run record](../results/reference/manifests/reference_run.json), [figure index](FIGURE_TABLE_INDEX.md) |
| Standalone Stage 22 | Fresh native encode, decode and integration from frozen histories. All 107 compared artifacts byte-identical, 153.14 s including verification | [Execution](../results/reference/manifests/audio_only_execution.csv), [completion](../results/reference/manifests/audio_only_completed.json) |

**Four expected differences.** Stage 20 scores contain elapsed time. Stage 21A decisions and fallbacks include lookup, selection and total assessment times. Removing exactly those timing fields leaves equal strings in every remaining field. Stage 20 source comparison recorded three optional r38 lookup columns in the original. The isolated rerun used the packed handoff and produced equal names, source labels and SHA-256 values for all 38 files. All 38 original external comparisons were byte-identical and the separate r38 archive was independently checked. Standalone timing tables, host logs, timestamps and historical report formatting are outside bitwise acceptance. No scientific discrepancy was waived.

## 2. Test environment and cost

The new environment used Windows 11 x64 build 26300, Intel Core i7-1195G7, CPython 3.12.10 and [pinned dependencies](../requirements.txt). The original Python patch level was 3.12.14. BLAS and OpenMP were each limited to one thread. Native liblc3 was the recorded MSYS2 UCRT64 1.1.3-1 build with the [verified SHA-256](ATTRIBUTION.md#native-codec).

| Stage | Seconds | Peak sampled tree RSS, MiB | Exit |
|---|---:|---:|---:|
| 20 | 32.679 | 233.79 | 0 |
| 20B | 118.969 | 302.31 | 0 |
| 20C | 136.452 | 415.46 | 0 |
| 21A | 140.287 | 623.98 | 0 |
| 22 | 91.478 | 430.15 | 0 |

Sum **519.865 s**. This includes extraction, original driver computation and embedded validation. Independent package parity, notebook execution and publication rendering ran separately. RSS is a process-tree sum sampled about every 350 ms. It can double-count shared pages and miss short peaks. Workload and machine load vary. B5-R median and 95th percentile host assessment times changed from 7.6 and 18.5 µs to 8.9 and 20.4 µs. Neither set estimates mobile execution or radio signaling cost.

The [execution guide](REPRODUCIBILITY.md) provides full commands. The measured sequence used **full_suite.py** with all five sealed archives, then **verify_results.py --mode full** on that output. Reference and quick runs used **run_all.py**. The independent audio-only run used **run_all.py --mode full --stage 22**. Each original driver used its own authenticated upstream inputs. No new experimental conditions were introduced.

## 3. Numerical reconciliation

### Pilot and static selection

Nine pilot component gates passed. Explicit event-tree checks on 600 pilot events differed by at most $3.775\times10^{-15}$. The Stage 20B implementation rechecked 38 maps, 2,490,368 ordered event paths and 132,345 distinct ordered tuples. Both scoring kernels matched across the four scenarios. The readable selection implementation reproduced **9,437,184** Stage 20B and **2,883,584** Stage 20C policy entries, with **79,691,776** Stage 20B feasibility bits checked. Full precision and tie-breaking were retained.

| Policy | Common Markov passes, H50, external or combined | Combined primary held risk × 10⁶, Stage 20C |
|---|---:|---:|
| B0 | 56,288 | 32.84775 |
| B1 | 60,974 | 23.02821 |
| B2 | 62,640 | 21.54960 |
| B3 | 65,458 | 17.54520 |
| B4-D, called B4 in 20B | 65,458 | 19.62610 |
| B4-T | Outside 20B | 18.30854 |

The left column counts 65,536 overlapping starts per case. B3 and B4 used 37 channels for 56,288 starts and 36 for 9,170. The remaining 78 lacked a feasible bank choice. The right column uses available primary starts, 31 for B1 and 32 otherwise. Its independent master seed was 20261217. The campaign includes 16,384 RF episodes, 729 locked cases, 161,664 case-episode records and 8,083,200 evaluated frame positions. The three Markov rules each had 32 resolved primary passes in this comparison.

In the separate 24-start diagnostic, B2 had eight resolved false passes and 16 ambiguous outcomes. B3 had 24 resolved passes. The diagnostic deliberately targets disagreements. It cannot estimate prevalence. The fixed-36 overhead comparisons include ties and cases of higher held risk. [Sensitivity and paired differences](FIGURE_TABLE_INDEX.md) retain the tradeoffs.

### Chronological controller

With master seed 20261218 the driver processed 32 base histories, three profiles, six policies and 6,000 events per session. Checks covered 69,120 decisions, 9,555 activations, 3,456,000 policy frames, 13,824,000 planned flag bytes, 68,544 complete epochs and 576 session records. The independent validator found zero overlap discrepancy and maximum conditional error $8.882\times10^{-16}$. Scalar CSA and probability-tree checks differed by at most $4.885\times10^{-15}$.

| Profile | B0 risk × 10⁶ | B5-R risk × 10⁶ | B5-R actual misses | B5-R minus B2-A paired 95% interval × 10⁶ |
|---|---:|---:|---:|---:|
| S0 | 72.867 | 9.059 | 2 | [−15.827, −3.012] |
| S1 | 51.955 | 6.284 | 2 | [−12.758, −0.468] |
| S2 | 43.901 | 5.297 | 1 | [−5.682, 0.214] |

All five losses were singleton events. B5-R fell back at 13 assessments. Across the three profiles the guard reduced changes from 2,270 under B3-Direct to 2,155, with mean enabled count falling from 36.890 to 36.801. Mean DATA attempts and duplicates per payload were 1.16128 and 0.03148 under B3-Direct, 1.16015 and 0.03129 under B5-R. These descriptive aggregates share histories. Full [session tables](../results/reference/tables/21A_sessions.csv) agree byte for byte, including overhead. Profile-specific comparisons use 32 independent units. Staleness, delayed restoration, restricted fallback and incomplete channel visits remain visible in [notebook 04](../notebooks/04_Dynamic_AFH_Controller.ipynb).

### Native audio

All **832** 60-byte packets matched, with 40-sample alignment. Each clip's independent native audit included 2,023 unique re-decodes. All 10,752 RF blocks, 2,236,416 retained positions and 43,008 content replays used the frozen histories. Receiver DATA controlled erasures. The 749 received-but-unconfirmed payloads were retained once. Loss counts were B0 32, B1-A 14, B2-A 12 and B5-R 5. All were isolated.

The seed 20261220 reproduced 24,576 conditional draws. The 340 draws already represented by the exactly-two-adjacent term were excluded from the residual. The independent checks include 2,236,416 singleton weights and 2,225,664 adjacent weights. All 72 expected-error paired intervals were reconstructed from session means. The largest absolute discrepancy across means, interval endpoints and fractional reductions was $2.22\times10^{-16}$. The cross-check bound is $5\times10^{-13}$ for floating reaggregation. The Stage 22 audit also checked 522 paired intervals across metrics.

| B5-R reference | Range of mean error reductions | Pointwise intervals below zero |
|---|---:|---:|
| B0 | 81.6135–90.9374% | 12 of 12 |
| B1-A | 50.3294–73.5797% | 7 of 12 |
| B2-A | 26.6122–68.3382% | 3 of 12 |

S0 speech 1272 expected error × 10⁶ was 145.20, 61.64, 36.22 and 18.68 in the order above with B5-R last. B5-R had higher expected adjacent-pair counts than B2-A in all profiles. Four clips share masks and do not quadruple the sample size. Normalized transport error against clean LC3 is a waveform metric. No subjective, sustained-burst or hardware claim follows.

## 4. Reproducibility and release checks

- **Precision.** Counts, keys, flags, masks, paths and selections require exact equality. The initial CSV gate allows relative $5\times10^{-12}$ and absolute $10^{-15}$ for floats. The subsequent file test was stricter as described in section 1. Rounded audit targets use half the last displayed unit with a small rounding allowance. None of these tolerances affects map selection. Matching native build tests require identical decoded output. Other builds allow one clean PCM count and $3.1\times10^{-7}$ absolute distortion only in the specified fixture checks, based on the prior independent maximum near $3.01\times10^{-7}$. No cross-platform execution is claimed here.
- **Code.** [38 tests passed](../results/reference/manifests/pytest.txt) in 43.41 s on the final measured test run. Dependency checks, Ruff checks, formatting checks and all seven CLI help entries passed. Tests include no-lookahead, remapping, guard reset, wrap, receiver deduplication, draw support, pairing and reference protection.
- **Notebooks.** [21 fresh-kernel execution records](../results/reference/manifests/notebooks.csv) cover seven in order per mode. Reference took 159.31 s, quick 159.53 s and full analysis 166.82 s while running concurrently. The saved reference has 80 Markdown cells, 65 executed code cells, 196 output records, 26 PNGs and nine audio controls. HTML export yielded 84 tables. Notebook validation, image inspection and embedded WAV checks passed. The codec-free reference route was exercised separately. Local Jupyter warned about unencrypted loopback TCP. No remote server was launched. Live browser MathJax rendering and subjective listening were outside the checks.
- **Limits.** Windows was tested. No WSL distribution was available. Authenticated release retrieval was checked with mock responses only. No live asset or CI deployment exists. [Private asset plan](ARTIFACTS.md) and [rights review](ATTRIBUTION.md) explain why archives, WLAN identifiers, private logs and binaries stay outside Git. The recommended software license is BSD-3-Clause, pending author approval. No project software license is granted in this edition.
- **Handoff.** The exact commit SHA, clean working-tree check, repository identity and file checksums accompany the review ZIP. Keeping those records outside the commit avoids a self-referential hash. The release requires explicit approval before any push.
