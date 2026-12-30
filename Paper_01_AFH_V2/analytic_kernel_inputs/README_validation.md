# Bluetooth AFH: analytical DATA failure-transition kernel validation
This is an independent private research checkpoint, not a change to the paper's controller, simulation corpus, or GitHub repository.

## Original inputs
Retrieve the user-owned pinned project:
https://github.com/majid-moradikia/Wireless_Research/tree/03428ec9750bfe805c88d6cbbe6786ff06918fc7/Paper_01_AFH

The original source data are intentionally not duplicated in this checkpoint. Place these CSVs from that commit in analytic_kernel_inputs/:
- 20_channel_link.csv (SHA256 1b9c4a1259f7c79102c11627ba9a2249fb62b099ffd28bcaa528b6b3cb75fbbb)
- 20_marginal.csv
- paper01_gfsk_per.csv (SHA256 6e5f7b6f1c542091ff1373a3c1023b24ff4ff5b574dd2e156a711fa71609b46e)
Filter the channel table to scenario external_only, preserving the header, as 20_channel_link_external_only.csv. The validator subsequently selects ext_off_local_off and all 37 channels. The PER curve selects 560-bit rows and per_jeffreys, performs linear interpolation of log odds versus SINR in dB, and clamps to the end values.

## Run
Requires Python 3, NumPy, pandas, SciPy. Run from the extracted checkpoint directory:
python clarity_review_markov_kernel/verify_occupancy_kernel.py
python clarity_review_markov_kernel/verify_sequence_risk.py
python analytic_kernel_inputs/validate_actual_per.py

The first two tests use synthetic PER functions and independently simulated CTMC histories to test the mathematics, not the paper's PHY calibration. The third uses the actual archived 37-channel powers and 560-bit PER calibration, with external occupancy 0.1, DATA duration 0.56ms, subevent period 1ms, and correlation times 0.25, 2, and 8ms. It simulates independent exponential holding times, 500000 paths per initial state at each correlation time. The Monte Carlo standard errors are empirical, not simultaneous confidence bounds and not evidence about hardware. The nominal archived 512-bridge marginal comparison is additional context; the primary deterministic generation is independent of the bridge fixture.

No results or controller decisions in the manuscript have been replaced. This is a deterministic analytical benchmark of the external-interference DATA kernel, not a deterministic treatment of the joint DATA/ACK kernel. Changing the primary estimator would require consistent joint-kernel treatment and full reevaluation.
