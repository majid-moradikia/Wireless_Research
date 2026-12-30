# Section VI-C: Interference persistence and AFH robustness

This folder contains the approved LaTeX source and figures for Section VI-C, result summary tables, and the scripts needed to regenerate them. The original simulations and their complete data remain in the unchanged sibling `Paper_01_AFH` project ([pinned original revision](https://github.com/majid-moradikia/Wireless_Research/tree/03428ec9750bfe805c88d6cbbe6786ff06918fc7/Paper_01_AFH)).

To reproduce in a clean checkout of this branch, from `Paper_01_AFH_V2/vic_review`:

```sh
python -m pip install numpy pandas scipy matplotlib
cp -r ../../Paper_01_AFH/results/stage23 .
cp -r ../../Paper_01_AFH/results/stage24_25 .
cp -r ../../Paper_01_AFH/results/stage26 .
python recompute_vic.py
python make_vic_figures.py
```

The original archived inputs are copied into the working directory for local reproduction rather than duplicated in the revision branch. The scripts reaggregate the held-history results; they do not rerun the original simulator. Stage 26 reuses the nominal 2-ms matched reference from Stage 24, rather than adding an independent observation. Conditional expected misses are model-based results, not measured hardware packet losses.
