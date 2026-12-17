# Private artifacts and offline verification

**Current status.** The five original v1 ZIPs are held privately outside Git. No release or upload has been approved. There is no published download address or approved tag. The reference notebooks and small demonstration data travel with the project. A full replay requires access to the sealed dependencies.

The [archive inventory](../results/reference/manifests/archives.csv) gives exact filenames, byte sizes, member counts and SHA-256 values. [The source register](../data/sources.csv) records version, origin, rights and role. [Reference file hashes](../results/reference/manifests/source_map.csv) identify individual retained members and any differences from their stored copies.

| Stage | Purpose | ZIP size (MiB) | Members |
|---|---|---:|---:|
| 20 | Pilot and frozen link inputs | 3.89 | 115 |
| 20B | Full counter and horizon analysis | 31.81 | 147 |
| 20C | Objective comparisons and held episodes | 135.69 | 191 |
| 21A | Continuous RF histories and controller replay | 188.57 | 240 |
| 22 | Paired transport and LC3 audio evaluation | 59.62 | 243 |

## Verify locally now

Obtain an authorized copy from the study custodian. Keep the original backup intact. Put one copy of each named ZIP in a private folder outside the checkout. A flat collection and the existing per-stage directories are both supported. Duplicate copies of the same named archive beneath the chosen root fail verification. Allow 439,972,476 bytes for the five compressed files and additional space for any work directories.

From the paper directory use Python 3.11 or later. Replace the example path with the root of the collection.

```console
python -B scripts/download_artifacts.py --archives ../../paper01-private
```

The command runs offline and writes no data. It checks the inventory against fixed names and hashes, verifies byte sizes and entire ZIP digests, then reads each member to check ZIP CRC, the internal SHA-256 manifest, safe paths and exact membership. Expect five passes and **936 members**. A mismatch requires the original upstream bytes. Keep suspect copies separate and recover the correct files before replay. Successful verification establishes file integrity only. It performs no simulation or native library loading.

## Conditions for a future release

1. Retain the immutable original set in restricted storage. Review archives recursively for machine paths, private logs, identifier fields, third-party materials, native binaries and redistribution obligations. See [attribution and terms](ATTRIBUTION.md).
2. Obtain the author's separate approval for the exact asset set, storage location and access list. A private Git repository alone does not settle rights to redistribute the files.
3. If sanitization or removal of dependencies is needed, create a separately versioned bundle with a source map, new manifest and dedicated verifier. Keep the original pinned v1 inventory unchanged. The command below accepts only byte-identical v1 archives. A sanitized replacement cannot pass that gate.
4. After approval, the custodian can publish eligible assets in an access-controlled private release or retain them in separate approved immutable storage. Record the actual tag or location, verify repository privacy and access, and independently retrieve and check every asset against its approved digest. Keep tokens and temporary signed URLs out of Git and reports.

## Authenticated download after approval only

If an exact v1 release is subsequently authorized and published in the private repository, install the GitHub CLI and sign in interactively. Replace `APPROVED_TAG` with the exact tag supplied by the custodian and choose an **unused** destination outside the checkout.

```console
gh auth login --hostname github.com
python -B scripts/download_artifacts.py --download --tag APPROVED_TAG --archives ../../paper01-new-copy
```

The script checks authentication, the exact private repository `majid-moradikia/Wireless_Research`, release tag, publication state and asset metadata. It requests only the five pinned filenames, then applies the same local verifier. Downloads never overwrite an existing folder. Treat an interrupted or failed download as unverified and use a fresh destination for retry. The transfer path has been exercised with simulated CLI responses only. Live transfer awaits an authorized release. If release access is unavailable, use the local procedure above.
