# Paper 01 AFH — reconciled trajectory-dependent DATA model and evidence

This version contains the numerical source, compact scientific result tables, and vector figures for the reconciled trajectory-dependent study. It is deliberately separate from the earlier scalar-occupancy simulation (`Paper_01_AFH`) and the prior V2 evidence (`Paper_01_AFH_V2`). Those versions are preserved. This folder is not a manuscript, a supplement, or a hardware certification dossier.

## Scope and result interpretation

- Steps 1–2: waveform-level trajectory PER and joint failure/end-state kernels, with independent direct-event comparison and model diagnostics. The receiver uses a synthetic DATA-only signal with ideal synchronization, equivalent band-limited Gaussian interference gated by CTMC states, and shared guarded payloads where specified. It is not a Wi-Fi waveform or production Bluetooth receiver validation. Pointwise comparison intervals are not family-wide equivalence tests or rare-event certifications.
- Step 3: adaptive AFH replay evaluates paired conditional expected deadline-miss risks for three policies at three external correlation times. It is not a count of simulated or measured failures. The fixed held link grid and paired histories/evaluation banks are explicit. The common threshold is tuned on disjoint training banks; mean exclusion time is matched within one percentage point, not identical on each history. History-only and approximate crossed history/bank intervals are different estimands.
- Step 4: three independent training banks with nested calibration resolution and a separate common high-resolution evaluation bank; seven frozen-lock comparisons. A separate direct test of the original fixed B5-R schedule at 8 ms uses 64,000 independently sampled offered positions with replacement and predeclared one-sided 95% Clopper–Pearson inference. It tests only the stationary synthetic mean of that fixed policy, not any per-window, other policy, future-link, or physical-device guarantee. The finite-bank approximate prediction and exact-binomial direct bound are distinct.

## Reproduce

Clone this version branch; the campaign commit `03428ec9750bfe805c88d6cbbe6786ff06918fc7` must also be available locally (fetch it if needed). Execute from `Paper_01_AFH_V3/`, in a disposable checkout. The original baseline files are byte-matched against their pinned Git blobs; `stage_pinned_inputs.py` will refuse to overwrite conflicts. The legacy GFSK primitive necessary to the trajectory receiver is included locally. Use Python 3.12 with NumPy, SciPy, pandas, matplotlib and a C compiler (gcc for accelerated receiver/kernel paths).

```sh
sha256sum -c SHA256SUMS.txt
python -m pip install numpy scipy pandas matplotlib
python stage_pinned_inputs.py ..
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python trajectory_step1/math/covariance_checks.py
python trajectory_step1/math/nonstationary_correlation.py
python trajectory_step1/ctmc/validate_ctmc.py
python trajectory_step1/ctmc/validate_shifted_geometry.py
python trajectory_step1/waveform/test_trajectory_phy.py
python trajectory_step1/ctmc/run_path_waveform.py --n 2048 --batch 64
python trajectory_step1/ctmc/summarize_path_waveform.py
python trajectory_step1/endpoints/endpoint_calibration.py --packets 32768 --batch 128
python trajectory_step2/math/independent_checks.py
python trajectory_step2/analytic/trajectory_bounds.py --chain-only
python trajectory_step2/analytic/robust_grid_vectorized.py
python trajectory_step2/analytic/split_replica_unbiased.py
python trajectory_step2/kernel/test_paths.py
python trajectory_step2/kernel/test_kernel.py
python trajectory_step2/kernel/run_kernel.py --fixed-atom 2048 --dynamic 512 --batch 64
python trajectory_step2/kernel/direct_kernel_validation.py --n 1024 --batch 64
python trajectory_step2/validation/synthetic_chronological.py
python trajectory_step2/validation/direct_waveform_events.py --n 512
python trajectory_step2/validation/compare_waveform_kernels.py --complete
python trajectory_step2/validation/check_endpoint_multiplicity.py
python trajectory_step2/validation/uncoupled_block_diagnostic.py
python trajectory_step2/analytic/static_checkpoint_diagnostics.py
python trajectory_step3/calibration/calibrate_bank.py --workers 3
python trajectory_step3/calibration/test_bank.py
python trajectory_step3/replay/run_replay.py --taus 8000 2000 250
python trajectory_step3/replay/threshold_check.py --taus 8000 2000 250
python trajectory_step3/direct/direct_event.py
python trajectory_step3/direct/direct_event.py --compare
python trajectory_step3/direct/check_matrices.py
python trajectory_step3/direct/independent_schedule_check.py
python trajectory_step3/audit/strata_identity_checks.py
python trajectory_step3/audit/audit_original.py
python trajectory_step3/audit/audit_replay.py
python trajectory_step4/calibration/calibrate_step4.py --banks eval --workers 4
python trajectory_step4/calibration/train_atom_shortcut.py --banks train1 train2 train3 --workers 4
python trajectory_step4/replay/replay_stability.py --wait
python trajectory_step4/direct/direct_reliability.py
python trajectory_step4/direct/stationary_prediction.py
python trajectory_step4/replay/replay_stability.py --aggregate-only
python trajectory_step4/audit/rare_event_exact_design.py
```

The Step 1 endpoint result uses precisely 32,768 completed draws from a longer stopped campaign; the listed rerun uses the same initial RNG stream and batch schedule. For the subsequent final campaigns do not change preregistration, sample sizes, seed roles or schedule identification. Calibration programs may refuse to overwrite finalized outputs; run in a fresh working tree, and do not overwrite the archived evidence. Several scripts update their own compact CSV/JSON outputs or require exact generated hashes. Compressed array byte digests can differ across software versions even when arrays agree. Exact archived replay is available by staging the corresponding matching source evidence, not by treating a fresh stochastic simulation as the same archived output. Logs of abandoned/superseded work and private notes are intentionally absent.

## Figures and tables

The five vector figures in `reconciliation/figures` are the exact candidate figure PDFs. `trajectory_state_data.csv` and `trajectory_variance_data.csv` are the single selected path and normalized boundary variance behind the trajectory illustration; it is not a population sample estimate. The matched replay figure data are `trajectory_step3/replay/summary_all_taus.csv` and `trajectory_step3/deliverables/figure_data.csv`; the robustness figure data are `reconciliation/figures/Fig_Step4_Calibration_Robustness_data.csv`, `trajectory_step4/direct/direct_primary_result.json`, and `trajectory_step4/direct/stationary_prediction.json`. Figure rendering from full internally generated arrays uses:

```sh
python reconciliation/figure_scripts/plot_trajectory_single_column.py
python trajectory_step3/deliverables/make_figure.py
python reconciliation/figure_scripts/make_calibration_robustness.py
```

The Step 3 figure script saves into its own deliverables directory; the published PDF is the approved copy. Rendering byte identity is not expected across software versions. The schematic figures are static vector illustrations.

## What is and is not in this public evidence version

`SHA256SUMS.txt` covers the published files except itself. `pinned_campaign_inputs.json` records the prior public Git commit, source/destination paths, and both byte and blob digests. `omitted_generated_evidence.json` enumerates exactly the excluded generated NPY, NPZ, CSV, and JSON files (paths, byte lengths, SHA256): raw CTMC paths, waveform trial/bit/count banks, calibration matrices, direct trials, complete locked schedules, complete session/window tables, and some diagnostic result arrays/tables. These are preserved separately in the completed evidence archives; they are not duplicated in the public repository. The public source plus included summaries allows assessment of the numerical claims and rerunning the model, but exact archive-level reanalysis requires the matching omitted inputs. To rehydrate from available full extracted evidence roots, use for example:

```sh
python stage_pinned_inputs.py .. --archived-evidence /path/to/extracted-step1 --archived-evidence /path/to/extracted-step2 --archived-evidence /path/to/extracted-step3 --archived-evidence /path/to/extracted-step4
```

The script verifies bytes before installing any omitted data. It reports how many files remain unavailable. It does not require or disclose private archive identifiers. No manuscript PDF/LaTeX, reviewer narratives, or private review logs are included.
