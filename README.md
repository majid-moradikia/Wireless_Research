# Wireless Research

**Majid Moradikia** · Private research portfolio

[**Paper 01 · Deadline-constrained, correlation-aware adaptive frequency hopping for Bluetooth LE Audio**](Paper_01_AFH/README.md) studies how ordered hops, correlated interference and delayed map changes affect receiver delivery and native LC3 audio. The working paper is unpublished.

**[Read the manuscript results and reproduce all nine figures](Paper_01_AFH/publication/README.md)** · [Explore the matched decisions](Paper_01_AFH/publication/Decision_replay.ipynb)

On the tested maps, accounting for persistent Wi-Fi activity improved estimates of deadline risk. A simpler controller with a stricter threshold closed much of the delivery gap when the two policies spent about the same time excluding a channel. The remaining difference was uncertain.

- [Start with the executed overview](Paper_01_AFH/notebooks/00_Research_Overview.ipynb)
- [Browse the publication exhibits](Paper_01_AFH/docs/FIGURE_TABLE_INDEX.md)
- [Inspect the validation report](Paper_01_AFH/docs/VALIDATION_REPORT.md)
- [Explore Stage 23 robustness across hopping identifiers, fading phases and Wi-Fi persistence](Paper_01_AFH/docs/STAGE23_RESULTS.md) · [Notebook 07](Paper_01_AFH/notebooks/07_Robustness.ipynb)
- [Test stricter thresholds and errors in interference assumptions in Stages 24 and 25](Paper_01_AFH/docs/STAGES24_25_RESULTS.md) · [Notebook 08](Paper_01_AFH/notebooks/08_Threshold_and_Mismatch.ipynb) · [Protocol](Paper_01_AFH/docs/STAGES24_25.md) · [Validation](Paper_01_AFH/docs/STAGES24_25_VALIDATION.md)

The study uses simulated radio links and recorded speech and music. Start with the saved outputs, or follow the [reproduction guide](Paper_01_AFH/docs/REPRODUCIBILITY.md) to rebuild them. Third-party assets retain their [own terms](Paper_01_AFH/docs/ATTRIBUTION.md).
