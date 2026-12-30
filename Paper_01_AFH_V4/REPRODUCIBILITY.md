# Reproduction and verification guide — V4

[Start here](README.md) · [Paper-to-evidence index](PAPER_MAP.md)

V4 has three distinct levels of reproducibility: public evidence checks/plot regeneration, replay/audit from the authorized frozen inputs, and original waveform/codec regeneration. These are not interchangeable. Keep an untouched snapshot for checksum verification and perform all reruns in a disposable working copy.

## 1. Public-only quick start

### A. Obtain the correct branch and check integrity

Use a terminal (Linux, macOS with the SHA-256 tool available, or Git Bash/WSL on Windows).

```bash
git clone --branch paper01-v4-restored --single-branch https://github.com/majid-moradikia/Wireless_Research.git
cd Wireless_Research/Paper_01_AFH_V4
sha256sum -c PUBLIC_SHA256SUMS
```

On macOS without `sha256sum`, use `shasum -a 256 -c PUBLIC_SHA256SUMS`. Expect 137 scientific files to verify. All 137 were independently retrieved and verified against the published SHA-256 checksums in the documentation audit. [PUBLIC_SHA256SUMS](PUBLIC_SHA256SUMS) intentionally lists only the public scientific snapshot; do not use the full checksum list on a public-only clone. The index and navigation documents are not scientific payloads and are outside the frozen checksums.

You can read the saved PDFs, CSV and JSON in a web browser without installing anything. Start with [Figure 4 data](trajectory_step3/replay/summary_all_taus.csv), [Figure 5 direct validation](trajectory_step4/direct/direct_primary_result.json), or the [complete paper index](PAPER_MAP.md).

### B. Set up the public numerical environment

Python 3 and a C compiler (GCC) are needed for waveform checks; plotting uses Python alone. A clean Python environment is recommended. The independent public-only checks used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8 and GCC 14.2.0. These are the versions used for this documentation check, not a claim that they are the exact original simulation environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 matplotlib==3.10.8
```

In Windows PowerShell, the virtual environment activation command is `.venv\Scripts\Activate.ps1`. Waveform checks were tested on a Linux/GCC environment; use WSL if a native Windows C compiler setup is not available.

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

The primary V3 trajectory calibration, locked schedule construction, direct waveform trials and primary figure drivers were retained in the separate sibling [V3 implementation and full workflow](../Paper_01_AFH_V3/README.md), and its own input archive is required for exact replay. The V4 folder preserves compact primary results and matching frozen input references; it does not duplicate all original drivers. The V3 guide documents the immutable campaign inputs and step-specific archives. Do not replace the primary trajectory model with the legacy scalar implementations under `review_gate/`.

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
