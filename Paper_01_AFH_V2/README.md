# Paper 01 — Bluetooth AFH, Version 2 revision checkpoint

This is a separate V2 research and manuscript revision checkpoint on the dedicated `paper01-v2` Git branch. It does not replace the original `Paper_01_AFH/` project, its published simulation code or archived results, and is not a new full-paper release. The approved Sections VI-A and VI-B LaTeX replacements, figures, mathematical validation code, and reproducibility evidence are organized here for continued review.

**Original frozen source:** [Paper_01_AFH at commit 03428ec9750bfe805c88d6cbbe6786ff06918fc7](https://github.com/majid-moradikia/Wireless_Research/tree/03428ec9750bfe805c88d6cbbe6786ff06918fc7/Paper_01_AFH). The branch point is main commit `98f59edc59f8082eecccb4f7e746720cd06222a6`, the merge of that frozen source, with identical Git tree `40b2c2405c709dd1cf56464fed30e079f967dae1`. No changes are intended to the original project or main branch.

## Approved manuscript material

- [Section VI-A LaTeX replacement as reviewed](via_revision/Section_VIA_Revised.tex)
- [Section VI-A as integrated in Overleaf V2](via_revision/Section_VIA_Overleaf_Integrated.tex): same numerical results and wording, with the redundant "selected" removed, Overleaf figure paths, and legacy figure-label aliases. The VI-A integration was verified in the complete 21-page V2 manuscript with zero LaTeX errors or warnings.
- [Risk-estimation figure (vector PDF)](via_revision/Fig_VIA_Estimation.pdf) · [PNG](via_revision/Fig_VIA_Estimation.png)
- [Remapping figure (vector PDF)](via_revision/Fig_VIA_Remap.pdf) · [PNG](via_revision/Fig_VIA_Remap.png)
- [Section VI-A standalone two-column review PDF](via_revision/Section_VIA_Review.pdf) and its LaTeX wrapper
- [Section VI-B approved LaTeX replacement](vib_review/Section_VIB_Candidate.tex)
- [Nominal continuous-AFH figure (vector PDF)](vib_review/Fig_VIB_Adaptive.pdf) · [PNG](vib_review/Fig_VIB_Adaptive.png)
- [System topology (vector PDF)](topology_revision/Bluetooth_WiFi_Interference_System_Model.pdf) and [revised transport figure (vector PDF)](fig_compact/Bluetooth_CIS_Transport_Figure.pdf)

These are the approved revision assets, not an assertion that the entire previously reviewed paper or any later section has been integrated. The prior system diagrams are supplied in their approved vector form; only the system-topology Python generator was available in this workspace. The approved subsections expect their figures under Overleaf's `figures/` directory; the Git checkpoint PDF assets reside under `via_revision/` and `vib_review/`. The full manuscript is not being copied here so unapproved later sections remain untouched. Overleaf is separately managed.

## Numerical evidence and reproduction

This material preserves the analytical review checkpoints and their detailed per-investigation documentation. It does not alter the original simulator or reproduce a new controller/hardware/audio campaign. The fixed-map held interference replays are unchanged original model-based conditional-risk estimates, not measured losses. Deterministic DATA kernel results use numerical integration of the occupation law; the joint DATA/ACK experiments still use sampled bridges. Keep those evidentiary distinctions when citing these results.

| Review component | Source and results |
| --- | --- |
| 1. Deterministic DATA occupation kernel | [Validation instructions](analytic_kernel_inputs/README_validation.md), [calibrated DATA kernel comparison](analytic_kernel_inputs/analytic_actual_per_validation.csv) |
| 2. Persistence and ordered hop effects | [Correlation investigation](analytic_kernel_inputs/correlation_investigation/README.md) |
| 3. Finite bridge uncertainty | [Bridge calibration investigation](analytic_kernel_inputs/bridge_calibration_investigation/README.md), [horizon uncertainty](clarity_review_markov_kernel/README_horizon_uncertainty.md) |
| 4. CTMC parameter uncertainty | [Finite scenarios and continuous-box bounds](analytic_kernel_inputs/ctmc_uncertainty_investigation/README.md) |
| 5. Delivery, missed ACK and duplicate count | [Joint ACK investigation](analytic_kernel_inputs/joint_ack_investigation/README.md) |
| 6. Consecutive CIS deadline losses | [Inter-event burst investigation](analytic_kernel_inputs/inter_event_burst_investigation/README.md) |
| VI-A phase census | [Static phase audit](analytic_kernel_inputs/static_phase_audit/README.md) |
| VI-A fixed-map held replay | [Locked 147-pair deterministic rescore](clarity_review_results/README.md) |
| VI-A original evidence | [Archived CSV extracts and verification](analytic_kernel_inputs/vi_a_original_evidence/README.md) |
| VI-B continuous AFH | [Archived dynamic sessions, paired comparisons and plotting audit](vib_review/README.md) |

Run commands from this V2 directory. Python 3, NumPy, SciPy, pandas and matplotlib are required; see each README for parameters, inputs, run cost, and numerical caveats. The original pinned calibration fixture snapshots and small source extracts are kept local so code can be reproduced from this directory. The README statements describing earlier private/read-only checkpoints accurately reflect their status at their creation; the checkpoint is now intentionally versioned here. Original reference snapshots file names and SHA256 values are retained for traceability.

To verify the source evidence and render the two approved VI-A figures:

```bash
python -m pip install -r requirements.txt
python analytic_kernel_inputs/vi_a_original_evidence/verify_original.py
python via_revision/make_via_estimation.py
python via_revision/make_via_remap.py
cd via_revision
pdflatex Section_VIA_Review.tex
pdflatex Section_VIA_Review.tex
```

The plotting scripts consume the stored deterministic fixed-pair rescore, horizon-uncertainty table, archived channel-hop sequence and held replay. Review PDF is included; a complete paper build is not part of this checkpoint.

To reproduce the approved VI-B results and figure from the V2 directory:

```bash
python vib_review/recompute_vib.py
python vib_review/make_vib_adaptive.py
```

The VI-B inputs reuse original pinned Git blob objects; this is a reaggregation of the archived bridge-based controller and held-replay results, not a rerun with the deterministic DATA kernel or a new experiment. Fixed-map response-sensitivity evidence comes from the joint ACK analysis checkpoint. The verified manuscript source preserves the distinction between conditional expected risk and sampled deadline-miss counts; the paired contrasts are over matched histories, with Holm adjustment across the three profiles.

### Storage and reproducibility exclusions

This V2 tree excludes caches, temporary build logs, duplicate ZIP packages, superseded diagrams and large regenerable detail outputs: `joint_ack_investigation/joint_blocks.csv`, `inter_event_burst_investigation/miss_count_pmf.csv`, `ctmc_uncertainty_investigation/continuous_box_cells.csv`, `static_phase_audit/choices.npz` (all under `analytic_kernel_inputs/`), and a duplicate console output. The corresponding generators are included together with smaller result/summary CSVs, so these files can be regenerated. No omitted generated file is an input required by the stored VI-A plotting scripts.

`SHA256SUMS.txt` inventories the checkpoint files for integrity. Changes should be committed on the dedicated branch, maintaining clear provenance for any future V2 results.
