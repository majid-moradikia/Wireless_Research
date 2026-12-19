# Reproduce Paper 01

**Stage 26.** Use the same pinned environment and run the [verification and simulation sequence](STAGE26_VALIDATION.md) in a fresh output folder. [Notebook 09](../notebooks/09_Matched_Persistence.ipynb) rebuilds the figure from [saved results](../results/stage26/) without a simulation. The [study manifest](STAGE26_SHA256SUMS.txt) uses paths relative to `Paper_01_AFH`. The [protocol](STAGE26.md) explains why the 2 ms rows come from the Stage 24 archive.

**Stages 24 and 25 share one runner.** Use the same Python environment, then follow the [study guide](STAGES24_25.md) and [Windows verification sequence](STAGES24_25_VALIDATION.md). Use fresh output directories for smoke and full runs. [Notebook 08](../notebooks/08_Threshold_and_Mismatch.ipynb) reads the [saved package](../results/stage24_25/) with `PAPER01_STAGE2425_DIR` unset. The [study hashes](STAGES24_25_SHA256SUMS.txt) use paths from the paper directory. No external comparison run is needed to reproduce the study.

**Stage 23 has a separate runner.** The five-stage commands here reproduce v1.0.0. For the robustness extension, install the same environment, then follow [Stage 23 execution](STAGE23.md#reproduction) and the [verified command sequence](STAGE23_VALIDATION.md). Its radio simulations use committed fixtures only. Notebook [07](../notebooks/07_Robustness.ipynb) defaults to [the saved Stage 23 tables](../results/stage23/). Leave `PAPER01_STAGE23_DIR` unset to review them. Stage 23 adds five tests to the original 38. Keep generated runs and logs out of commits.

Start in the paper directory. Use a fresh path for each invocation and keep the five original ZIPs outside Git. For an exported review ZIP, extract it first. No credentials or Internet access are needed after obtaining the authorized inputs and installing dependencies.

## 1. Environment

The tested system was Windows 11 x64 build 26300, Intel Core i7-1195G7 at 2.90 GHz, CPython 3.12.10. Historical drivers recorded CPython 3.12.14. The numerical environment includes NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8 and Pillow 13.0.0. [The installation lock](../requirements.txt) includes JupyterLab 4.7.0, nbclient 0.11.0 and the test tools. The package is installed in editable mode so notebooks can find the checkout data. Do not move the environment after installation.

### Windows PowerShell

Use the [Windows setup](../README.md#2-start-on-windows) with **python** resolving to CPython 3.12. If the launcher does not register that interpreter, give its executable explicitly. To use a per-user Python installation and keep the environment outside a synced directory, this is an alternative installation.

```powershell
$local = [Environment]::GetFolderPath('LocalApplicationData')
$base = Join-Path $local 'Programs\Python\Python312\python.exe'
& $base --version
$envDir = Join-Path $local 'Paper01\review-env'
& $base -m venv $envDir
$python = "$envDir\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip install --no-build-isolation --no-deps -e .
& $python -m pip check
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
```

For offline installation, add `--no-index --find-links <wheel-directory>` to the first pip install command and use `--no-index` for the editable install. The wheel collection must cover the target Python and platform.

### Native dependency

Inspect [attribution](ATTRIBUTION.md). The original Stage 22 archive contains the tested Windows x64 PE library named **liblc3.so.1**. The filename alone does not identify the platform. The isolated full replay uses the authenticated copy. For live notebook and pytest calls, use a directory containing that build or obtain the [MSYS2 UCRT64 package](https://packages.msys2.org/package/mingw-w64-ucrt-x86_64-liblc3) version 1.1.3-1 from a trusted distribution. Verify the extracted binary before loading it. A different package version can change output.

```powershell
$archives = "../../Private_backup_Paper01_v1/Paper_01_AFH"
& $python scripts/download_artifacts.py --archives $archives
$native = (Resolve-Path "$archives/Stage22_LC3_Audio_Evaluation_v1/native").Path
$expected = "970f6d805e215cc17df962c64e21449af3da97e09cb4a14a5f943bbd0e9c0329"
if ((Get-FileHash "$native/liblc3.so.1" -Algorithm SHA256).Hash -ne $expected) { throw "Wrong LC3 build" }
$env:PAPER01_LC3_DIR = $native
& $python -c "from afh.audio import NativeLC3; c=NativeLC3(); print(c.sha256, c.delay)"
```

For a flat collection of sealed ZIPs, the native folder becomes available after a full run in `suite/run_22/22/native`. Adjust the location above accordingly. An explicit codec check raises **CodecUnavailable** for a missing or unloadable library. The notebook labels offline playback and can use retained PCM and packets. It never synthesizes PLC. The library delay must be 40 samples, with 160 input samples and 60 bytes per 10 ms frame.

### Linux review path

Linux was **untested** on this host. WSL is absent. The following is a portability recipe for reference and quick modes. Use a compatible CPython 3.12 with venv, a C runtime and suitable wheels. Windows-only pins have platform markers. Additional platform packages may be resolved by pip.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_results.py
python scripts/run_all.py --mode quick --out results/generated/linux-demo
python -m pytest -q
python -m jupyterlab
```

For native Linux playback checks, install the distribution's liblc3 shared library or build the corresponding tagged [upstream codec](https://github.com/google/liblc3) with its Meson build instructions. Point `PAPER01_LC3_DIR` to a trusted directory with the ELF liblc3.so.1 or liblc3.so, or use the system loader. Check `python -c "from afh.audio import NativeLC3; print(NativeLC3().delay)"`. Windows binaries cannot serve this role. The sealed Stage 22 driver requires Windows x64. Use that platform for the five-stage exact replay.

## 2. Run modes and checks

The commands in the [start guide](../README.md#3-choose-an-execution-mode) use **scripts/run_all.py**. It accepts a locked mode file, rejects a mismatched selection, checks hashes and creates a new directory. It never refreshes the retained reference. Keep full outputs private because original drivers write local paths into logs. The tested suite used about 1.16 GB of extracted and generated files, in addition to the original 440 MB of ZIPs. Leave extra space for temporary files. On the review host the full stages took approximately 8 min 40 s plus verification. The [validation report](VALIDATION_REPORT.md) separates stage costs.

| Run | Outputs under the chosen destination |
|---|---|
| Reference | 87 acceptance rows and ten publication series with raster and vector exports |
| Quick | `demo_events.csv` and `demo_maps.csv`. Fixed S0 history 0 and combined start 1000 are separate examples |
| Full | `suite/execution.csv`, private logs, authenticated input trees, numerical reruns, parity report, checkpoints and figures |
| Full with `--stage 22` | Frozen-history audio workload, checks and `suite/run_22/22/rerun` including received audio |

Each successful run ends with **completed.json**. A partial folder preserves evidence for diagnosis. Retry in a new location. The five numerical drivers are part of the [sealed dependencies](ARTIFACTS.md). They run from isolated copies with their original selection locks and archived fixtures. Stage 20 starts at the validated link tables and r38 model handoff. The campaign does not regenerate the original field captures, instrument calibration or original recordings. See [migration](MIGRATION.md).

For measured stage execution without publication exports, the following commands are the two steps used in the audit. The first performs the complete driver workload. The second independently replays the package functions on its output. They assume the Windows variables above.

```powershell
& $python -B -u scripts/full_suite.py --archives $archives --out ../../Full01
& $python -B -u scripts/verify_results.py --mode full --full-root ../../Full01 --out ../../Check01
```

When using **run_all.py** instead, point the verifier to **the suite subdirectory**, e.g. `../../FullReview01/suite`. Stage 22 alone consumes its 92 packed dependencies, including frozen Stage 21A evidence. Use the following after the audio-only run.

```powershell
& $python scripts/verify_results.py --mode full --audio-only --full-root ../../AudioReview01/suite
```

## 3. Notebooks and regression tests

For interactive work, start JupyterLab after setting environment variables and restart existing kernels. For sequential fresh kernels use the executor. It selects the environment's Python, removes previous outputs from the working copy, isolates Jupyter state, validates counters, checks notebook text and saves only new files. Local kernel communication is for a trusted machine. Do not expose the kernel ports to a network.

```powershell
& $python scripts/execute_notebooks.py "notebooks/*.ipynb" --check-only --require-png
& $python scripts/execute_notebooks.py "notebooks/*.ipynb" --cwd . --mode reference --output-dir results/generated/ref-books --require-png
& $python scripts/execute_notebooks.py "notebooks/*.ipynb" --cwd . --mode quick --output-dir results/generated/demo-books --require-png
$env:PAPER01_FULL_ROOT = (Resolve-Path "../../Full01").Path
& $python scripts/execute_notebooks.py "notebooks/*.ipynb" --cwd . --mode full --output-dir results/generated/full-books --require-png
& $python -m pytest -q --durations=5
& $python -m ruff check src scripts tests
```

For interactive full mode also set `$env:PAPER01_MODE = "full"`. Use `"quick"` for demonstration or `"reference"` for the default. The executor supplies its own explicit mode to each kernel. Quick notebooks label displayed comparisons as reference context. Full mode reads regenerated study tables and still uses the same fixed worked examples. Individual plots and notebook displays can differ in rendering between platforms.

The tests skip the separate full parity test without **PAPER01_FULL_ROOT** and native-only assertions without liblc3. A skipped test is not proof of parity. The full test expects a complete five-stage suite. Set the native and full-root variables for the 38-test Windows run. If a hash or study gate fails, preserve the failed output, confirm the environment and obtain the pinned input again. Never edit a reference value to make the check pass.
