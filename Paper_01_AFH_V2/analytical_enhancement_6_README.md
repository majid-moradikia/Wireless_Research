# Enhanced inter-CIS deadline-loss burst analysis (proposed)

The original exact deterministic DATA kernels, nominal external occupancy p_X=.1, and pinned CSA #2 hopping schedule are used to score correlated losses across CIS events. Event miss kernel L_n=(product F_{h_n,s}) P_X(T_ISO-S T_SE); success kernel J_n=P_X(T_ISO)-L_n. For fixed, deterministic maps/schedules and a stationary exogenous CTMC, the ordered matrix products compute consecutive-loss probabilities, count PMF and run-threshold probabilities. Independent comparisons use the identical event-specific marginals, not a single averaged PER. The results are deterministic numerical evaluations of the synthetic model, not new hardware or controller simulations. The selected extreme phase examples are diagnostic, not representative.

Run from archive root with Python 3, NumPy, SciPy:

    python analytic_kernel_inputs/inter_event_burst_investigation/investigate_inter_event_bursts.py
    python clarity_review_joint/check_consecutive_losses.py

The first program uses the pinned CSA #2 valid-input implementation and the previously validated deterministic DATA matrices. The independent synthetic test checks against exhaustive binary event patterns (including probability and moment calculations), without treating synthetic rates as physical results. The prior reference input data and derivation provenance are included; no original tracked source implementation or manuscript edit was made by this analysis. Original repository majid-moradikia/Wireless_Research, commit 03428ec9750bfe805c88d6cbbe6786ff06918fc7, Paper_01_AFH.

The probabilities do not establish a perceptual-quality impairment or validate a new adaptive policy. Correlation can increase adjacent-loss risk while decreasing the chance of any loss over a horizon.
