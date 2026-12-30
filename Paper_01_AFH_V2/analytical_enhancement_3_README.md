# Bluetooth AFH — finite bridge-estimation and risk-certification investigation

Analytical enhancement 3, proposed (not yet inserted into Overleaf V2).
No original controller, joint DATA/ACK kernels, hardware claims, or original manuscript overwritten.

## Reproduction
Use Python 3 with NumPy and SciPy. From the archive root:
1. Run `python analytic_kernel_inputs/bridge_calibration_investigation/investigate_bridge_calibration.py` to regenerate the nominal calibrated kernels, bounds, and fixed-map results. Input snapshots and deterministic reference are included.
2. Run `python analytic_kernel_inputs/bridge_calibration_investigation/scan_threshold.py` for the full-map 65,536-start threshold scan and examples (H=50).
3. For independent Hoeffding/KL/atom-KL horizon diagnostics, see `clarity_review_markov_kernel/README_horizon_uncertainty.md`. Restore pinned original phy.py/interference.py to actual_ref from the original repo (not duplicated here); config and PER tables are included. The methods have separate 95% confidence events, each across all three bridge counts.

Main mathematical result: simultaneous componentwise intervals for F propagate by nonnegative matrix multiplication and averaging, uniformly for all candidate maps built from that calibrated bank. The report's Bernstein+DKW combination is a secondary, tighter audit; the recommended manuscript starts with range-aware Hoeffding and may use simpler binary-KL inversion if justified. Confidence only concerns Monte Carlo bridge integration conditional on the model assumptions.
