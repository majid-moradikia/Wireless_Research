# Section VI-B review checkpoint: dynamic AFH

The approved Section VI-B replacement and new vector figure describe the **original bridge-based controller and held-replay campaign**. No controller, map schedule, physical history or audio outcome was regenerated. All samples/estimates are conditional on the paper's synthetic RF model.

## Archived input provenance

Pinned repository: https://github.com/majid-moradikia/Wireless_Research/tree/03428ec9750bfe805c88d6cbbe6786ff06918fc7/Paper_01_AFH

All input files below are from `results/reference/tables/` in that commit. Local byte content was verified against the exact Git blob IDs using `git hash-object`. The table files in this V2 checkpoint reuse the original immutable Git blobs, so their content is byte-identical and no additional source data download is required.

| File | Git blob SHA | Role |
|---|---|---|
| 21A_sessions.csv | 3a4cffbbf5e945471d06cc66499cabd764c9c275 | 576 session summaries; original dynamic means, paired contrasts and figure inputs |
| 21A_epoch_summary.csv | 4f08a992f0613733cbff5b5bbb940f9b4fd9dd4f | complete windows, stale-gate rescoring, DATA channel utilisation |
| 20B_coverage.csv | bdebf4c01e292645bb281202c0fbabf83957753f | original directional-source forecasts, full map, H50 |
| 21A_recovery.csv | bbf8ca5e3229a27e82f7de1dd8b886a12633aee6 | completed-restoration medians and censored exclusion spells |
| 21A_miss_runs.csv | 9208f98c4fa013557f56e621a15c6e0e4b9494f2 | sampled run lengths |
| 21A_assessment_runtime.csv | 38c2e583226fabd4e95548376d3803ba7baede2c | original runtime ledger, retained for provenance (not used by this subsection) |

Additional fixed-cardinality cost data were independently checked by the review agent against the pinned `20C_held_paired.csv` (blob `821d6ec63379665a2940407ebb665e7e12b812b3`) and summary `20C_held_paired_summary.csv` (blob `0ec6d70ea545cc111636e1757956fa25bff8812c`). All 32 primary fixed-36 combined-source pairs are available and original-model-feasible. The fixed-cardinality replay evidence is also available in the V2 [original evidence checkpoint](../analytic_kernel_inputs/vi_a_original_evidence/). The fixed-map joint-feedback diagnostic comes from the earlier [joint ACK analysis checkpoint](../analytic_kernel_inputs/joint_ack_investigation/) and uses recreated original 512-bridge calibration. No new physical validation is implied.

## Reproduce the figure and manuscript numerical audit

Required: Python 3, NumPy, pandas, SciPy, Matplotlib and the exact archived source tables above. Run from this `vib_review/` directory:

```
python recompute_vib.py
python make_vib_adaptive.py
```

The figure script uses `21A_sessions.csv` and `paired_recomputed.csv` (created by the first script); it writes `adaptive_figure_means.csv`, `adaptive_figure_paired.csv`, `Fig_VIB_Adaptive.pdf` (vector, 7.1 × 2.62 in), and `Fig_VIB_Adaptive.png` (400 dpi). It independently recomputes means for six policy/profile comparisons as appropriate, derives B5-R minus B2-A paired differences over 32 equally weighted matched histories in each profile, 95% pointwise Student t intervals with 31 degrees of freedom, and Holm-adjusted p-values across the three profile contrasts. Assertions check archive rounded means and the earlier exact paired calculations. Only the S0 contrast survives Holm adjustment at 5%. For map-change rate, each session is exactly one minute. All data are in original probability/count units except risk converted to ppm for plotting.

`recompute_vib.txt` and `adaptive_figure_validation.txt` record the numeric checks. `adaptive_preview_144.png` is a 144-dpi direct PDF render checked at final double-column aspect ratio. The figure is designed for the IEEE figure* float at full text width, **not** single-column shrinkage.

`Section_VIB_Candidate.tex` preserves the exact user-approved insertion, using existing paper labels. It references `figures/Fig_VIB_Adaptive.pdf` in the Overleaf manuscript; the vector file is stored alongside this source for GitHub. Unapproved later subsections are not included. The previous review did not rerun the controller. This checkpoint versions the approved material independently of Overleaf.

No supplementary material is needed to interpret the section. The complete raw archive is retained as reproducibility evidence, not separate necessary reading.
