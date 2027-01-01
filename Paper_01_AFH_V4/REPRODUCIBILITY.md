# Reproduction and verification guide — V4

[Start here](README.md) · [Paper-to-evidence index](PAPER_MAP.md)

V4 has three distinct levels of reproducibility: public evidence checks/plot regeneration, replay/audit from the authorized frozen inputs, and original waveform/codec regeneration. These are not interchangeable. Keep an untouched snapshot for checksum verification and perform all reruns in a disposable working copy.

## 1. Public-only quick start

### A. Obtain the correct branch and check integrity

Use a terminal (Linux, macOS with the SHA-256 tool available, or Git Bash/WSL on Windows).

```bash
git clone --branch paper01-v4-reproducibility-review --single-branch https://github.com/majid-moradikia/Wireless_Research.git
cd Wireless_Research/Paper_01_AFH_V4
sha256sum -c PUBLIC_SHA256SUMS
```

On macOS use `shasum -a 256 -c PUBLIC_SHA256SUMS`. On Windows the Python verifier below performs the integrity check too. [PUBLIC_SHA256SUMS](PUBLIC_SHA256SUMS) covers this V4 review tree. [MANIFEST.json](MANIFEST.json), [SHA256SUMS](SHA256SUMS) and [the frozen public list](frozen/PUBLIC_SHA256SUMS) retain the original release inventory. Its paths are relative to an **original** V4 root at [0b42b3ca](https://github.com/majid-moradikia/Wireless_Research/tree/0b42b3ca22c29a618e0f3f06044e8f4a3e8d04ee/Paper_01_AFH_V4). Keep the sibling Paper 01 and V3 directories for the pinned traffic, drivers and Figure 4 checks.

You can read the saved PDFs, CSV and JSON in a web browser without installing anything. Start with [Figure 4 data](trajectory_step3/replay/summary_all_taus.csv), [Figure 5 direct validation](trajectory_step4/direct/direct_primary_result.json), or the [complete paper index](PAPER_MAP.md).

### B. Set up the public numerical environment

Python 3 and a C compiler (GCC) are needed for waveform checks; plotting uses Python alone. A clean Python environment is recommended. The independent public-only checks used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8 and GCC 14.2.0. These are the versions used for this documentation check, not a claim that they are the exact original simulation environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 matplotlib==3.10.8
```

In Windows PowerShell use `.venv\Scripts\Activate.ps1`. Section 4 covers native x64 Windows. Use Python 3.12 with assertions enabled. From the untouched review tree run the following read-only checks.

```bash
python -B -m unittest discover -s tests -p "test_*.py" -v
python -B verify_v4.py
python -B v4_recovery/evaluation/activation_diagnostics.py --check v4_recovery/evaluation/activation_v1
python -B v4_recovery/bidirectional/feedback_intervals.py --check
```

The last two commands provide targeted checks. The first diagnostic verifies the 32 pairs against archived scenario means. The full regenerated session file is external. The second reconstructs the feedback intervals from archived means and standard errors.

### C. Regenerate four saved result figures from public data

In a **disposable** checkout, with the environment enabled and working directory still at `Paper_01_AFH_V4`:

```bash
python v4_recovery/evaluation/plot_recovery.py
python v4_recovery/audio/plot_audio.py
```

The first script writes the three PDF figures for Figs. 6–8 in `v4_recovery/evaluation/`. The second writes the Fig. 9 PDF and PNG in `v4_recovery/audio/`; it only uses saved CSVs, so it does not require the private audio inputs or liblc3. Both commands were independently executed successfully from public files. Generated PDF metadata may differ even when the plotted data are identical.

### D. Run public waveform smoke checks

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u trajectory_step1/waveform/test_trajectory_phy.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u v4_recovery/bidirectional/test_reverse.py
```

Both commands passed in an independent public-only run: 15,600 projection decisions and 720 full-waveform decisions for the forward model, and 2,304 paired decisions for the reverse model. These tests assess the synthetic waveform implementation, not the entire frozen experiment or device compliance. The reverse test writes its validation JSON; use a disposable copy.

## 2. Authorized full-evidence replay

This section describes the original private snapshot. Run its full checksum command **before** copying any review code. For a new replay with the corrections, use Section 4. The original public result CSVs intentionally retain their historical fields. The [review supplement](V4_CORRECTIONS.md) gives the corrected interpretation.

The [manifest](MANIFEST.json) identifies 174 scientific files, of which 137 are on GitHub and 37 larger array/session artifacts are provided in the matching private V4 evidence ZIP. Obtain the exact archive from the corresponding author via an authorized private channel. Do not substitute V2/V3 arrays or recreate missing evidence from summary tables. Extract the archive in a separate location, preserving its internal paths so that `trajectory_step*`, `v4_recovery`, `vid_stage`, `review_gate`, and the checksum files are siblings.

Before any rerun, from that evidence root:

```bash
sha256sum -c SHA256SUMS
```

Expect 174 scientific entries to pass. Make a working copy afterward for reruns. The following are documented entry points from the archived implementation. They require the corresponding frozen inputs (the public-only commands in Section 1 do not) and were audited during creation of the reviewed V4 package; they were not re-executed in the public-only documentation check.

### A. Audit frozen evidence first

```bash
python v4_recovery/evaluation/audit_recovery.py
python v4_recovery/qa/independent_math_checks.py
python vid_stage/simulation/audit_dense_sparse.py
python vid_stage/simulation/audit_independent.py
```

### B. Recompute the restored V4 static, dynamic and robustness diagnostics

```bash
python v4_recovery/evaluation/static_replay.py
python v4_recovery/evaluation/adaptive_recovery.py
python v4_recovery/evaluation/robust_grid.py
python v4_recovery/evaluation/gamma_recovery.py --stage score
python v4_recovery/evaluation/plot_recovery.py
```

These consume the matching locked schedules and train/held receiver banks, use the protocol's fixed definitions and seeds, and write the relevant summaries/figures. Do not interpret finite-grid results as proof over a continuous parameter rectangle.

### C. Recompute numerical reliability and feedback audits

```bash
python v4_recovery/math/validate_v4_math.py
python vid_stage/simulation/adjacent_erasure.py
python vid_stage/simulation/primary_sparse.py
python v4_recovery/math/multievent_replay.py
python v4_recovery/bidirectional/test_response_kernel.py
python v4_recovery/bidirectional/joint_kernel.py
python v4_recovery/bidirectional/evaluate_feedback.py
python v4_recovery/bidirectional/evaluate_feedback.py --direct
python v4_recovery/audio/burst_window.py
```

These work on the corresponding restored archived receiver-bank, schedule and trial inputs; several scripts update their saved JSON/CSV results. The burst-window calculation uses frozen event kernels and does not itself need native codec inputs.

## 3. Original experiment and native audio rebuild

The sibling [V3 implementation](../Paper_01_AFH_V3/README.md) contains the preserved primary drivers. The [staging helper](prepare_replay.py) checks their hashes and stages the required ones with the V4 code. This permits a fresh primary simulation from public inputs. Rechecking the exact original campaign arrays still requires those archives. Do not replace the trajectory model with the legacy scalar implementations under `review_gate/`.

V4-specific calibration entry points (computationally more expensive than replay; read each script and protocol before running):
- [Forward calibration](v4_recovery/evaluation/calibrate.py) and [corner calibration](v4_recovery/evaluation/calibrate_corners.py).
- [Erlang trajectory calibration/scoring](v4_recovery/evaluation/gamma_recovery.py).
- [Joint response calibration](v4_recovery/bidirectional/calibrate.py) and [direct joint waveform trials](v4_recovery/bidirectional/direct_waveform.py).

The native LC3 distortion rebuild via [lc3_markov.py](v4_recovery/audio/lc3_markov.py) additionally requires native liblc3 and the original authorized Stage 22 archive at:

```text
v4_recovery/audio/local_archive/Wireless_research/Paper01_Stage22_Audio_Evaluation_Results_v1.zip
```

Original input SHA-256: `89d07602e35a275947f42b47670edac7901fb68906d3bad5529d9038f46627df`. The owner-supplied excerpts, raw audio and encoded LC3 packets are not redistributed here. This input is not necessary for reading the manuscript, verifying the public snapshot, plotting already saved results, or the non-codec audits. Decoder error is normalized PCM distortion rather than perceptual audio quality.

There is no one-command claim of complete from-scratch reproduction using this public clone. The scientific conclusions depend on the exact versions, finite banks, experimental protocols and frozen schedules described in the V4 manuscript.

## 4. Rebuild the review comparison

Use the review checkout with its Git history, including commit `0b42b3ca22c29a618e0f3f06044e8f4a3e8d04ee`. Keep the numerical environment from Section 1 active throughout. Run sequentially and stop on the first error. The following commands use two **new external directories**. The staging helper checks the inherited driver and traffic digests and excludes saved result tables from the new run. No network access is required after environment setup.

### Stage the inputs

On Linux with GCC, start in the review `Paper_01_AFH_V4` directory.

```bash
review="$PWD"
run="$(mktemp -d)/review"
control="$(mktemp -d)/control"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
python -B prepare_replay.py "$run"
cd "$run"
```

For the tested x64 Windows alternative use PowerShell. Zig builds the two unmodified C sources as Windows libraries with the filenames expected by the existing loaders.

```powershell
$review = (Get-Location).Path
$parent = Join-Path $env:TEMP ("paper01-" + [guid]::NewGuid())
$run = Join-Path $parent "review"
$control = Join-Path $parent "control"
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = "1"
$env:MPLBACKEND = "Agg"
$env:PYTHONUTF8 = $env:PYTHONDONTWRITEBYTECODE = "1"
python -m pip install --only-binary=:all: --no-deps --target "$parent/compiler" ziglang==0.13.0
python -B prepare_replay.py "$run" --zig "$parent/compiler/ziglang/zig.exe"
Set-Location "$run"
```

### Primary and secondary replays

From the new run directory, both shells accept these commands. The primary driver checks the hashes of all 96 regenerated external histories. The direct waveform driver freezes its own sampling manifest before the first trial.

```text
python -B trajectory_step1/waveform/test_trajectory_phy.py
python -B v4_recovery/bidirectional/test_reverse.py
python -B trajectory_step3/calibration/calibrate_bank.py --workers 1
python -B trajectory_step3/replay/run_replay.py
python -B trajectory_step3/deliverables/make_figure.py
python -B trajectory_step4/direct/direct_reliability.py
python -B trajectory_step4/calibration/calibrate_step4.py --workers 1 --banks eval
python -B trajectory_step4/direct/stationary_prediction.py
python -B v4_recovery/evaluation/calibrate.py --workers 1
python -B v4_recovery/evaluation/static_replay.py
python -B v4_recovery/evaluation/adaptive_recovery.py
python -B v4_recovery/evaluation/calibrate_corners.py
python -B v4_recovery/evaluation/robust_grid.py
python -B v4_recovery/evaluation/gamma_recovery.py --stage both --workers 1
python -B v4_recovery/evaluation/audit_recovery.py
python -B v4_recovery/evaluation/plot_recovery.py
```

Each adaptive replay writes a fresh `v4_recovery/evaluation/runs/activation_v1_*` directory. To reproduce the compact supplement using the **archived** summary and the new session rows, choose a fresh output directory and run the following from the same shell.

```text
python -B "$review/v4_recovery/evaluation/activation_diagnostics.py" --sessions "$run/v4_recovery/evaluation/adaptive_sessions.csv" --out "$run/pairs"
python -B "$review/v4_recovery/evaluation/activation_diagnostics.py" --check "$run/pairs"
```

### Optional extended checks

Run these from the new run directory. The sparse audit requires two byte-identical copies of the newly regenerated primary schedule at the two historical paths. This aliases the same schedule for the check. It supplies no independent schedule evidence.

```text
python -B -c "from pathlib import Path; import shutil; d=Path('trajectory_step4/replay/old'); d.mkdir(parents=True); shutil.copyfile('trajectory_step3/replay/tau8000/schedules.npz',d/'schedules.npz')"
python -B vid_stage/simulation/primary_sparse.py
python -B v4_recovery/bidirectional/calibrate.py
python -B v4_recovery/bidirectional/direct_waveform.py
python -B v4_recovery/bidirectional/evaluate_feedback.py
python -B v4_recovery/bidirectional/evaluate_feedback.py --direct
```

The last command creates `direct_joint_summary_replay_v2.json` once. A previous file at that path causes an error to protect earlier evidence. For native audio set `PAPER01_STAGE22_ARCHIVE` to the absolute path of the authorized ZIP from Section 3 and `PAPER01_LC3_DIR` to the directory containing liblc3. The archive path defaults to the historical location. A system loader lookup is supported on Linux. The output records the loaded binary's basename and SHA-256. The code stops if provenance cannot be verified.

```text
python -B v4_recovery/audio/lc3_markov.py
python -B v4_recovery/audio/plot_audio.py
```

### Same-platform control and comparison

Still in the same shell, stage unchanged source files from the original Git objects with identical banks. Only the primary and adaptive drivers need to run again. This step leaves all Git branches and tracked files alone.

```text
python -B "$review/prepare_replay.py" "$control" --control-for "$run"
python -B "$control/trajectory_step3/replay/run_replay.py"
python -B "$control/v4_recovery/evaluation/adaptive_recovery.py"
python -B "$review/verify_v4.py" --replay "$run" --control "$control"
```

Append `--extended` to the final command after the sparse and feedback replays. Append `--extended --audio` after also running native audio. The comparison reports archival cost differences explicitly. A cost difference at 2 or 8 ms, loss of cost matching, a changed risk estimate, or a changed same-platform control fails verification. At 0.25 ms any archival cost difference requires a matching control. See [the numerical report](V4_CORRECTIONS.md) for the observed residual. Compare decoded values across systems. ZIP metadata, line endings, execution times, native library digests and last-bit floating-point differences can vary.
