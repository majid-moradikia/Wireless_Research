# Attribution and rights

Private review copy prepared 17 December 2026. The author has not approved external release or granted a license for the project software. Each third-party component retains its own terms. Keep these credits with the excerpts, derived audio, rendered notebook outputs and any further copies. No contributor or source organization is represented as endorsing the study.

## Recordings

[Stage 16B preparation metadata](../data/audio/sources.json) identifies the exact source bytes, direct URLs, recording pages, channel counts, original durations, sample offsets and gains. [The inventory](../data/sources.csv) pairs SHA-256 hashes of the original compressed sources with those of the prepared PCM files used in Stage 22. Only short prepared excerpts and derivatives are included. The source URLs describe provenance and can change independently of the frozen hashes.

### Speech

Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, *LibriSpeech: An ASR corpus based on public domain audio books*, ICASSP 2015. These excerpts from LibriVox readings are from the [LibriSpeech corpus](https://openslr.org/12/), licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Both are modified as described below. When reusing them, credit the corpus, preserve the license link and indicate changes.

| Clip | Subset and recording | Source copy |
|---|---|---|
| `speech_1272` | dev-clean, 1272-128104-0000 | [Qwen-Audio FLAC](https://raw.githubusercontent.com/QwenLM/Qwen-Audio/main/assets/audio/1272-128104-0000.flac) |
| `speech_237` | test-clean, 237-126133-0019 | [Interspeech tutorial FLAC](https://huggingface.co/kehanlu/interspeech-tutorial/resolve/main/samples/237-126133-0019.flac?download=true) |

### Music

- **Piano.** Ludwig van Beethoven, Piano Sonata No. 14 in C-sharp minor, Op. 27 No. 2, I. Adagio sostenuto. Paul Pitman, piano, recorded for [Musopen](https://musopen.org/music/278/ludwig-van-beethoven/sonata-no-14-in-c-sharp-minor-moonlight-op-27-no-2/). The [specific recording page](https://commons.wikimedia.org/wiki/File:Ludwig_van_Beethoven_-_sonata_no._14_in_c_sharp_minor_%27moonlight%27%2C_op._27_no._2_-_i._adagio_sostenuto.ogg) documents Musopen's worldwide public domain release.
- **Band.** John Philip Sousa, *The Stars and Stripes Forever*, performed by the United States Army Band. The [specific recording page](https://commons.wikimedia.org/wiki/File:The_Stars_and_Stripes_Forever_-_U.S._Army_Band.ogg) identifies the U.S. government performance and its U.S. public domain status. Check local terms before distributing outside the United States.

### Changes made to all four excerpts

Stage 16B averaged channels, resampled to 16 kHz using `scipy.signal.resample_poly` with the reduced ratio where needed, and selected the first run of three 20 ms blocks above −20 dB relative to the peak block RMS in the first 12 seconds with room for 208 frames. It scaled each excerpt to a sample peak of −3 dBFS and rounded to signed 16-bit PCM. Offsets below use the 16 kHz clock. Gains are rounded here. The original metadata retains full precision.

| Clip | Input | Start (samples) | Start (s) | Gain (dB) |
|---|---|---:|---:|---:|
| `speech_1272` | mono FLAC, 16 kHz | 8,960 | 0.56 | +5.3161 |
| `speech_237` | mono FLAC, 16 kHz | 9,280 | 0.58 | +1.5400 |
| `music_piano` | stereo Vorbis, 44.1 kHz | 72,640 | 4.54 | +25.4338 |
| `music_band` | stereo Vorbis, 44.1 kHz | 5,760 | 0.36 | +2.1855 |

Stage 22 reused the 33,280-sample WAVs. Further derivatives include LC3 packets, clean decoded audio, audio with native packet loss concealment under controlled or simulated erasures, waveform displays and embedded audio players. These modifications were made by the study team.

## Native codec

The Windows x64 reference used Google's [liblc3](https://github.com/google/liblc3) from MSYS2 UCRT64, package `mingw-w64-ucrt-x86_64-liblc3` version **1.1.3-1**. The [original package record](liblc3_PKGINFO.txt) gives build timestamp 1739512896 (14 February 2025 at 06:01:36 UTC). See the [Apache License 2.0 text](liblc3_LICENSE.txt). These terms cover the codec. No DLL or executable is included in Git.

For live checks, obtain the pinned official package for Windows x64 or use the authorized frozen Stage 22 native directory. Point `PAPER01_LC3_DIR` to the directory containing the library. Compare the DLL SHA-256 with `970f6d805e215cc17df962c64e21449af3da97e09cb4a14a5f943bbd0e9c0329` before use. Another build can change numerical results. Review applicable licenses, notices and dependencies before distributing binaries.

## WLAN and simulation evidence

The supplementary WLAN data come from [NIST, DOI 10.18434/mds2-2553](https://doi.org/10.18434/mds2-2553). Consult the [NIST policy](https://www.nist.gov/open/license) and dataset terms. Raw profiles remain private pending review of identifiers and redistribution terms. See [local verification](../data/wifi/README.md). The synthetic RF histories, controller decisions and associated study tables are original research outputs. The [data guide](../data/README.md) separates these from the measured profiles and recorded audio.
