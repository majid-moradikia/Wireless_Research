# Section VI-A targeted deterministic-kernel audit (review, not controller replacement)

Two independent reevaluations compare original 512-bridge DATA estimates against deterministic occupation-law numerical quadrature using the same nominal p_X=.1, tau_X=2 ms, four scheduled opportunities, 50-event horizon, and original pinned CSA #2 valid-input hopping implementation.

1. All 65,536 activation counters and all 38 full/single-exclusion candidate maps, reselecting B0/B1/B2/B3 under original bridge and deterministic scores; compare coverage against each corresponding common Markov criterion and transfer original choices to deterministic-risk assessment. Exact here means deterministic integral model evaluated numerically, not hardware ground truth. Counts are overlapping phase census, not independent statistical trials. Includes original archive count/score parity, comparisons at equal K, and near-threshold decision examples.
2. The 147 original distinct map/start pairs against unchanged archived held interference replay estimates (no reselection). Both IID-marginal and ordered Markov scores are recomputed.

From the archive root with Python 3, NumPy and pandas:

    python analytic_kernel_inputs/static_phase_audit/audit_static_phases.py
    python clarity_review_results/rescore_primary.py

Relevant calibration and original reference snapshots are included. Repo provenance: majid-moradikia/Wireless_Research, Paper_01_AFH, pinned commit 03428ec9750bfe805c88d6cbbe6786ff06918fc7. These are new read-only static audits; original dynamic controller runs, joint ACK kernels and audio experiments have NOT been changed or rerun.
