# Bluetooth AFH enhancement 5: duplicate count and feedback sensitivity

Proposed manuscript enhancement, not inserted yet. The analytical model is the original sequential U/R/C delivery-confirmation model, conditional on shared RF history. Recreated nominal 512-path joint bridge calibration and original DATA/ACK PER lookups give exact recursion for the *sampled* kernel, not population-level exact quadrature or hardware results. The archive includes targeted nominal horizon checks, ACK impairment and recognition parameter sweeps, duplicate-count tails, probabilities and moments. No original controller or GitHub files changed.

Run from archive root using Python 3 with NumPy, pandas, SciPy:

    python analytic_kernel_inputs/joint_ack_investigation/investigate_joint_ack.py
    python clarity_review_joint/check_recognition_sensitivity.py
    python clarity_review_joint/check_duplicate_count_pmf.py

The source provenance and archived reference metrics are documented in the joint investigation script; the pinned original repo is majid-moradikia/Wireless_Research, commit 03428ec9750bfe805c88d6cbbe6786ff06918fc7, Paper_01_AFH. Included reference CSV/calibration data snapshots are from that version. Scripts rebuild original bridge sampling using fixed seeds 2001, 2002. The count-PMF synthetic tests independently verify tail, mean, second moment and variance; the averaged-horizon variance uses the mixture distribution, not just average event-conditional variance.

The result is conditional on stationarity, fixed hopping maps and calibrated synthetic channel model; alpha is a modeled duplicate-recognition probability rather than a standardized configurable Bluetooth parameter.
