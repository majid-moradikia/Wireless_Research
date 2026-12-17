# Data guide

Use [sources.csv](sources.csv) to identify the input, source version, rights, purpose and exact bytes. A `tracked` path is relative to the paper directory. An `external` filename identifies a file held outside Git. The `sha256` column covers that file, including the gzip or ZIP wrapper. For recorded audio `source_sha256` is the digest of the compressed original before excerpt preparation. Blank fields are inapplicable or have no approved remote location. Row counts exclude CSV headers and count PCM samples for WAVs.

## 1. Measured WLAN profiles

The three original NIST files stay outside the checkout. [The WLAN guide](wifi/README.md) provides provenance, timings, permitted access steps and an offline verifier. This material supports the earlier supplementary analysis only. Clocks are local to each trace. The main simulation has no dependency on synchronized WLAN measurements.

## 2. Synthetic histories and study outputs

[Archive digests](../results/reference/manifests/archives.csv) identify the complete v1 evidence. [The file map](../results/reference/manifests/source_map.csv) ties compact results to their archived members. The [private storage guide](../docs/ARTIFACTS.md) explains acquisition and verification. The full archives retain the original model and event generators, configuration, seed roles, map choices, policy outcomes and per-file hashes. Keep the complete histories together, including the continuous RF paths, event times and shared packet randomness. Reordering a counter window or resampling one policy breaks the original pairing.

The following compact extracts support demonstrations and regression checks. Each derives from an existing run. Only the full evidence supports the complete numerical comparisons.

| Files under `fixtures/` | Role and selection |
|---|---|
| `paper01_gfsk_per.csv`, `paper01_gfsk_ack_per.csv` | Simulated DATA and ACK link tables used in Stage 20. |
| `bridges_primary.npz` | Stage 20B primary overlap samples, 512 draws per source and supported endpoint pair. |
| `static_choices.npz` | Frozen Stage 20B and 20C examples. Starting counters 0, 1000, 8192, 31819, 32247 and 65520 include wraparound cases. |
| `demo_21a_j0.npz` | First 50 events of the chronological demonstration, with RF and frame evidence. |
| `controller_s1.npz` | First 1,200 events and 24 decision epochs from S1, history 0, six policies. |
| `audio_draws.npz` | Frozen Stage 22 draw records used by the multierasure estimator. |
| `audio_events.npz` | Four-policy playback blocks S1/history 0/block 0 and S0/history 6/block 5. Includes the S0/history 1/B5-R conditional risks for all 28 blocks. Indices start at zero. |

The 32 base histories are the independent units in Stages 21A and 22. Different profiles share a base history. Each clip in a replay uses the same receiver loss mask. More clips or more conditional draws do not increase the number of independent RF observations.

## 3. Recorded speech and music

The four files in [audio/](audio/) are the exact Stage 22 inputs, each 2.08 s at 16 kHz, signed 16-bit mono. [sources.json](audio/sources.json) preserves source and excerpt metadata verbatim. The historical `inputs/<key>.wav` names now resolve to `data/audio/<key>.wav` with matching `input_wav_sha256`. No regeneration or download is needed for these excerpts.

[Attribution and modifications](../docs/ATTRIBUTION.md) covers recording-specific terms, the excerpt rule, gains, changes, native codec package and license. [Reference audio](../results/reference/audio/) includes packet matrices, error tables, clean and controlled decodes, and selected recovered WAVs. Predeclared and post hoc examples are kept separate. Native LC3 regeneration requires the matching library. Reference playback uses the retained WAVs and works offline.
