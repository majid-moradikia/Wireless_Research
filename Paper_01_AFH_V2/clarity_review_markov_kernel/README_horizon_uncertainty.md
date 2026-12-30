# Private nominal H=50 bridge-uncertainty diagnostic

Run from this folder: `OPENBLAS_NUM_THREADS=1 python -u test_uncertainty_horizons.py`.
The script emits uncertainty_horizons_output.csv and prints a text summary.

Dependencies: numpy, scipy, pandas; local test_uncertainty_nominal.py and
verify_occupancy_kernel.py; actual_ref/{phy.py,interference.py,pilot.json,
paper01_gfsk_per.csv,paper01_gfsk_ack_per.csv}; local sibling
../analytic_kernel_inputs/correlation_investigation/investigate_correlation.py
and ../analytic_kernel_inputs/analytic_actual_per_validation.csv.

The exact nominal DATA kernels are read from the independently validated
deterministic kernel CSV. The original PHY lookup and rejection bridge
sampler were fetched from the user's Wireless_Research/Paper_01_AFH repository.
The sibling CSA #2 valid-input implementation identifies pinned source
commit 03428ec9750bfe805c88d6cbbe6786ff06918fc7 in its documentation.
The exact code verifies the original event-57372 hop sequences for both maps.

Parameters: stationary p=.1, tau=2 ms, original nominal channel/PHY,
512/2048/8192 accepted bridges per endpoint, seed 2001 per N, H=50,
access address 0x8E89BED6. Bounds are separately familywise for each
method across all 148 entries and the three N values (alpha=.05/3 per N);
cross-method joint claims require more alpha allocation.
The selected near-threshold full-map start (15567) is explicitly post hoc:
it minimizes absolute difference of exact 50-event risk from 1e-4 over all
circular starts. It is a diagnostic of resolution, not a representative
pre-specified inference case. Kernel-level simultaneous bounds cover it
even though the example was chosen post hoc.

No GitHub commits or manuscript edits. Results are private validation
diagnostics, not original paper campaign performance or hardware measurements.
