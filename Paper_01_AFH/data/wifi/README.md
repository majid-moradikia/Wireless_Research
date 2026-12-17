# Supplementary WLAN profiles

The earlier Stage 14 trace study used three WLAN profiles from [NIST, DOI 10.18434/mds2-2553](https://doi.org/10.18434/mds2-2553). The study's r38 inventory, trace QC and metrics records identify the source and original compressed files. The [source inventory](../sources.csv) records full SHA-256 values. Each relative clock starts at zero. The last start plus its 2.2 ms duration gives the span.

| Original gzip file | Bytes | CSV rows | Positive PHY segments | Last start (s) | Span (s) |
|---|---:|---:|---:|---:|---:|
| `2412.0 MHz wlan profiling.csv.gz` | 23,215 | 2,730 | 893 | 6.937820 | 6.940020 |
| `2437.0 MHz wlan profiling.csv.gz` | 6,424 | 666 | 206 | 2.816400 | 2.818600 |
| `2462.0 MHz wlan profiling.csv.gz` | 3,179 | 306 | 93 | 2.585670 | 2.587870 |

**Scope.** Each channel has its own relative `Start Time` and durations in seconds. These clocks provide no common wall time. Decoded WLAN segments omit unobserved energy and give no paired Bluetooth or receiver measurements. The earlier analysis split each trace chronologically for 70/30 selection and replay. The initial ERP header annotation for 2437 and 2462 MHz was adjusted from 0 to 50 µs on parsed copies only. Original PHY data and gzip files were preserved. The main synthetic RF simulation runs independently of these traces.

## Check an authorized local copy

1. Consult the [NIST policy](https://www.nist.gov/open/license) and the terms attached to the dataset. The original profiles contain identifier fields and the retained evidence does not establish permission for redistribution. They stay outside Git and the review package.
2. Obtain the original compressed files via the DOI record or an authorized private copy of the archived inputs. Place all three files directly in one private folder **outside** the checkout. Preserve the names in the table. Recompression can change the SHA-256 even if decompressed text is identical.
3. From the paper directory run the following with Python 3.11 or newer, substituting the folder you used.

```console
python -B scripts/verify_wlan.py --directory ../../wlan-private
```

The offline verifier checks byte lengths, compressed SHA-256 values, gzip decoding, required CSV fields and row counts. It reports only filenames, counts and digests. A missing file or mismatch stops verification. Recover the original version before comparing historical results. The command does not reproduce the earlier trace analysis.
