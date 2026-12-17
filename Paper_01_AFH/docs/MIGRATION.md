# From archived evidence to a reviewable package

## Evidence boundary

The source inventory and read-only backup live outside this checkout. The baseline includes the 265 manifest entries of **Paper01_Stage19A_Consolidated_r38.zip**, SHA-256 `8643f92a979a03fae15a14bf954de456a8b1aa2b961ec5786350c7e61852ac50`. Historical context through Stage 19A is summarized in the [catalog](EXPERIMENT_CATALOG.md). The five [v1 archives](../results/reference/manifests/archives.csv) contain the executable numerical drivers, original data dependencies, per-file manifests, uncertainty routines, detailed episode records and independent validators. The private portfolio log and absolute inventory paths remain with the custodian.

There are two reproducibility layers. The package provides readable shared implementations, deterministic examples and full-array cross-checks. The [archive runner](../scripts/reproduce_archives.py) launches authenticated original programs in isolated directories for the full workload. It verifies input bytes again after execution. Retaining the original high-throughput drivers avoids a silent substitution of the selection kernel, simulator, seed allocation or postprocessing. The compact Git tree alone supports review and demonstrations. Exact full regeneration additionally needs the private assets.

## Lineage and equivalence

| Original | Package entry and notebooks | Comparison |
|---|---|---|
| Pilot config, legacy link curves, radio, activity and CSA #2 | [Model crosswalk](MODEL_AND_NOTATION.md#7-source-crosswalk), 00–02 | Verbatim configuration and link tables, deterministic scalar examples, wrap and first 50 event checks |
| Stage 20 event kernels and Stage 20B cycle tables | [Reliability](../src/afh/reliability.py), [simulation](../src/afh/simulation.py), 02–03 | Re-evaluate both models for every unique ordered tuple in four scenarios |
| Stage 20B cycle and Stage 20C objective | [Optimization](../src/afh/optimization.py), 03 | Recompute circular windows, exact tie repair, packed feasibility and both selection collections |
| Stage 21A controller, chronology, replay | [Controller](../src/afh/controller.py), 04 | Recompute assessments from the locked forecast lookup. Check active maps, requests, recovery state and every activation against the pinned drivers |
| Stage 22 native interface and probability decomposition | [Audio](../src/afh/audio.py), [metrics](../src/afh/metrics.py), 05 | Packet hashes, decoded PCM, mask identity, quadrature, conditional draws, paired intervals and reductions |
| Driver outputs and original statistical reports | [Visualization](../src/afh/visualization.py), 06 | Regenerate linked publication series from both retained and rerun tables |

The [driver inventory](../results/reference/manifests/drivers.csv) records original code, input tables, resolved configuration and lock digests. [Frozen dependency comparisons](../results/reference/manifests/dependencies.csv) identify 48 byte-equal NPZ handoffs from the immediately preceding stage. Eleven map, kernel and calibration files link 20B to 20C. Four H50 selection files link 20C to 21A. Thirty-two session frame files and the schedule link 21A to 22. Additional packed files are verified by their original complete manifests. The Stage 22 configuration pins the exact Stage 21A archive hash.

[Source map](../results/reference/manifests/source_map.csv) lists the relative original member and both its digest and that of the retained file. Repeated destinations indicate multiple original inputs to the same teaching extract. [Fixture definitions](../data/README.md) and the [dictionary](DATA_DICTIONARY.md) give indices and shapes. The short examples preserve original event order, common random numbers and channel-map ordering. No extra observations enter the aggregate tables. The older pilot JSON is retained verbatim, including historical text about intended scope. Later resolved parameters and seed schedules are recorded in [studies.json](../configs/studies.json) and the catalog.

## Updating the package

Regenerate into an unused directory. Compare with [parity](../src/afh/parity.py) and run the tests, check notebook outputs and audit the diff before considering an explicit reference update. A future change to a frozen input requires a new version, provenance, independent review and an update of dependent digests. No script refreshes the retained reference. Keep private histories and run logs out of Git. [Storage and permissions](ARTIFACTS.md) describe the separate review for assets.
