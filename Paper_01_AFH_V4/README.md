# Paper 01 AFH V4 — restored scientific implementation and evidence

This branch/folder is a separate version, not a replacement for V2 or V3. It restores the broad analysis using the validated trajectory-dependent shared-payload GFSK model. No manuscript, private editorial reviews, raw audio, encoded LC3 packets, or data subject to redistribution restrictions are included in the GitHub release.

## Contents
- `v4_recovery/evaluation`: new full-counter static-map diagnostics, independent trajectory calibration, nominal adaptive scenarios, cost matching and stress cases, nonexponential Erlang waveform experiment, discrete parameter grid, plots and implementation audit.
- `v4_recovery/bidirectional`: synthetic response waveform, joint X/Y trajectory kernels, marked delivery/confirmation/duplicate process, direct waveform and independent matrix checks.
- `v4_recovery/math`: independent mathematical tests, parameter sensitivity and confidence bounds, full fixed-session count/run and triple-risk replay.
- `v4_recovery/audio`: native LC3 erasure replay, expected singleton/double distortion and conditional rare-pattern integration, loss-count checks and figure. The original prepared archive is an owner-supplied input; we do not redistribute audio or packets. Native LC3 loss-free hashes are verified against that archive.
- `vid_stage/simulation`: validated adjacent-loss split-estimator code and compact tables.
- `trajectory_step*` and `review_gate`: essential immutable V3/V2 input paths and source paths retained so newly recovered programs can use the same relative imports.

The GitHub folder retains text code, compact scientific tables, plots and manifests; the private V4 evidence ZIP additionally contains the exact array/receiver-bank inputs/results marked as not present on GitHub in MANIFEST.json. To reproduce, unpack the separate owner evidence ZIP at the same folder, validate `sha256sum -c SHA256SUMS`, and obtain the authorized original Stage 22 audio archive separately at path `v4_recovery/audio/local_archive/Wireless_research/Paper01_Stage22_Audio_Evaluation_Results_v1.zip` (SHA-256: 89d07602e35a275947f42b47670edac7901fb68906d3bad5529d9038f46627df). That input is not required to compile the manuscript, reproduce already saved tables, or run non-audio tests.

Python 3 with NumPy, SciPy, pandas, Matplotlib and a C compiler (gcc) are required; native liblc3 is needed for actual audio reconstruction. Scripts use the documented fixed seeds and frozen schedules. The prior V3 evidence and its raw archives remain separately versioned. The results are synthetic model calculations, not measured Bluetooth/Wi-Fi behavior or device reliability, and the finite held calibration is not an exhaustive population law or proof of zero risk. Replaying many model positions does not make them independent received packets. Audio distortion is relative to the loss-free decoder output and is not a listening-quality score.

Prior refs (unchanged): `main` 98f59edc59f8082eecccb4f7e746720cd06222a6; `paper01-v2` 2a077f7df5e44ce937a3b3aa9c0ed99977875d70; `paper01-v3-reconciled` 6effc674469693168678ea5ae83edc0a3009aea5.
