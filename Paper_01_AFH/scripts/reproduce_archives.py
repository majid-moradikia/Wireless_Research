"""Check or reproduce the five sealed Paper 01 v1 result packages offline.

Python 3.11+ is enough for verification, which writes nothing. For execution
use the scientific Python environment recorded in each archive (Python 3.12,
NumPy, SciPy, pandas, Matplotlib, Pillow and their recorded dependencies).
Stage 20 figure labels need Segoe UI or DejaVu Sans. Stage 22 needs Windows
x64 for its original native LC3 binary. Each package supplies its own pinned
inputs, so outputs from a rerun never replace the inputs to a later stage.

    python reproduce_archives.py --archives PATH --verify-only
    python reproduce_archives.py --archives PATH --stage 20B --execute --work NEW_DIR
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


# Exact input digests copied from the independently verified v1 inventory.
# The untrusted source directory cannot override this list or the commands.
ARCHIVES = {
    "20": ("Revised_Pilot", "53e4f7a957988e5517ca64b6f22ebd3983d385e298b91a9f56363953a6f2cdd9"),
    "20B": ("Counter_Horizon", "e5c80b6edd440fa866322905afb044e80677aa17a02e5e548270da6d4bf7cf78"),
    "20C": ("Objective_Disagreement", "c312e7892ff345e4c12af21cb5fc1c1a21a694cb088d6a58fd6794bac045b3b0"),
    "21A": ("Chronological_Controller", "6d0e3407312f8e3d3e65153be5839c0890444dddb8eaac2c2bdfc1c270b2883e"),
    "22": ("Audio_Evaluation", "89d07602e35a275947f42b47670edac7901fb68906d3bad5529d9038f46627df"),
}

# Original numerical driver, offline flags, then original independent checks.
# Stage 22 runs its native and probability auditors within the driver.
COMMANDS = {
    "20": ("run_pilot.py", [], ["check_results.py"]),
    "20B": ("stage20b.py", [], ["verify20b.py"]),
    "20C": ("stage20c.py", ["--packed-inputs"], ["verify20c.py", "verify_held20c.py"]),
    "21A": ("stage21a.py", ["--packed-inputs"], ["verify_frames21a.py", "verify_control21a.py"]),
    "22": ("stage22.py", ["--packed"], []),
}

# Compare each row in the original order. No run logs, paths, timing or RAM.
TABLES = {
    "20": "bank_summary selections matched_summary paired_differences long_summary long_risk_concentration",
    "20B": "web_audit pilot_regression coverage screening tradeoffs held_counts held_paired_summary",
    "20C": "reference_audit coverage objective_summary objective_pairs diagnostic_targets "
    "held_counts held_policy_summary held_paired_summary calibration_summary",
    "21A": "activations sessions summary paired_summary epoch_summary recovery",
    "22": "codec radio_counts prob_summary audio_sessions objective audio_paired_summary examples",
}


def require(ok, message):
    """Keep all safety and integrity gates active even in optimized Python."""
    if not ok:
        raise ValueError(message)


def protect_reference(path: Path) -> None:
    """Forbid any run inside the retained reference tree, including through a link."""
    frozen = (Path(__file__).resolve().parents[1] / "results/reference").resolve()
    if path.resolve().is_relative_to(frozen):
        raise ValueError("Choose an unused directory outside results/reference")


def locate(root, stage):
    """Accept either a flat ZIP collection or the original per-stage layout."""
    name = f"Paper01_Stage{stage}_{ARCHIVES[stage][0]}_Results_v1.zip"
    paths = [p for p in root.rglob(name) if p.is_file()]
    require(len(paths) == 1, f"Expected exactly one {name} below {root}, found {len(paths)}")
    return paths[0]


def verify(stage, path, destination=None):
    """Hash the entire archive, then read every member to EOF for CRC and SHA.

    If requested, copy only the verified plain bytes to fresh files. Strip
    the single ZIP wrapper directory to keep paths short on Windows.
    """
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require(actual == ARCHIVES[stage][1], f"Unexpected archive SHA-256 for {path.name}: {actual}")
        stream.seek(0)
        with ZipFile(stream) as archive:
            names = archive.namelist()
            prefix = names[0].split("/", 1)[0] + "/"
            manifest = "SHA256SUMS.txt" if stage == "22" else "results/SHA256SUMS.txt"
            raw = archive.read(prefix + manifest)
            entries = {manifest: hashlib.sha256(raw).hexdigest()}
            for line in raw.decode("utf-8").splitlines():
                digest, name = line.split("  ", 1)
                require(name not in entries, f"Duplicate manifest entry {name}")
                entries[name] = digest
            require(
                len(names) == len(entries) and set(names) == {prefix + n for n in entries},
                f"ZIP and manifest membership differ for {stage}",
            )
            if destination is not None:
                destination.mkdir()
            for name, digest in entries.items():
                rel = PurePosixPath(name)
                require(
                    rel.parts
                    and rel.as_posix() == name
                    and not rel.is_absolute()
                    and ".." not in rel.parts
                    and "\\" not in name
                    and ":" not in name,
                    f"Unsafe member {name}",
                )
                data = archive.read(prefix + name)
                require(hashlib.sha256(data).hexdigest() == digest, f"Bad SHA-256 for {name}")
                if destination is not None:
                    target = destination / rel
                    require(destination in target.resolve().parents, f"Outside fresh work tree: {name}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as f:
                        f.write(data)
    print(f"PASS {stage}  {len(entries)} members, CRC and SHA-256  {actual}", flush=True)
    return entries


def check_environment(stage, folder):
    """Identify missing dependencies before starting any numerical driver."""
    if stage == "22":
        require(
            sys.platform == "win32"
            and platform.machine().lower() in ("amd64", "x86_64")
            and sys.maxsize > 2**32,
            "Stage 22 requires Windows x64 and its bundled LC3 library",
        )
    name = {"20": "preflight.json", "22": "config.json"}.get(stage, "config_resolved.json")
    config = json.loads((folder / "results" / name).read_text(encoding="utf-8"))
    for package, expected in config.get("environment", config)["packages"].items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            raise ValueError(f"Missing {package} for {stage}, original version {expected}") from None
        if installed != expected:
            print(f"Version difference for {stage}: {package} {installed} (original {expected})")


def compare(reference, output):
    """Require equal shape, headers, counts, strings, and close floating values.

    The tolerances test reproduction only. The archived algorithms still
    compare unrounded risks to the original threshold without any tolerance.
    """
    with (
        reference.open(encoding="utf-8-sig", newline="") as a,
        output.open(encoding="utf-8-sig", newline="") as b,
    ):
        original, rerun = csv.reader(a), csv.reader(b)
        fields = next(original)
        require(next(rerun) == fields, f"Changed columns in {output}")
        rows = 0
        for rows, (expected, observed) in enumerate(zip(original, rerun, strict=True), 1):
            for key, x, y in zip(fields, expected, observed, strict=True):
                if x == y:
                    continue
                # Different integer counts or categorical values must fail.
                if "." in x or "e" in x.lower():
                    try:
                        if math.isclose(float(x), float(y), rel_tol=5e-12, abs_tol=1e-15):
                            continue
                    except ValueError:
                        pass
                raise ValueError(f"{output.name}, row {rows}, {key}: expected {x!r}, obtained {y!r}")
    require(rows, f"Empty reference {reference.name}")
    print(f"PASS {output.name}  {rows:,} data rows", flush=True)


def execute(stage, folder, entries):
    """Use an isolated working directory for each unchanged original driver."""
    script, options, checks = COMMANDS[stage]
    new = folder / "rerun"
    require(not new.exists(), f"Output already exists: {new}")
    # Stage 20 optionally looks for an older handoff in the user's Downloads.
    # The packaged handoff is sufficient. Keep that lookup local to the run.
    env = dict(
        os.environ,
        HOME=str(folder),
        USERPROFILE=str(folder),
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(folder / ".mplcache"),
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONUTF8="1",
    )
    env.pop("PYTHONOPTIMIZE", None)
    for args in [[script, "--out", new.name, *options], *[[check, new.name] for check in checks]]:
        print(f"Stage {stage}  {' '.join(args)}", flush=True)
        subprocess.run([sys.executable, "-B", "-u", *args], cwd=folder, env=env, check=True)
    # Confirm all inputs, including the on-disk reference, survived unchanged.
    for name, expected in entries.items():
        with (folder / name).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected, f"Changed input {name}")
    for table in TABLES[stage].split():
        name = table + ".csv"
        compare(folder / "results" / name, new / name)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--archives", type=Path, required=True, help="Directory containing the original v1 ZIPs"
    )
    parser.add_argument("--stage", choices=[*ARCHIVES, "all"], default="all")
    parser.add_argument("--work", type=Path, help="Fresh short directory, required only with --execute")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-only", action="store_true", help="Verify archive bytes without writing (default)"
    )
    mode.add_argument("--execute", action="store_true", help="Extract, execute originals, audit and compare")
    args = parser.parse_args()
    stages = list(ARCHIVES) if args.stage == "all" else [args.stage]
    paths = {s: locate(args.archives, s) for s in stages}
    if not args.execute:
        for s in stages:
            verify(s, paths[s])
        return
    if args.work is None or args.work.is_symlink() or args.work.exists():
        parser.error("--execute requires --work pointing to a new directory")
    work = args.work.resolve()
    protect_reference(work)
    work.mkdir(parents=True)
    print(f"Retaining all work under {work}", flush=True)
    # Authenticate and check every selected package before any simulation.
    manifests = {s: verify(s, paths[s], work / s) for s in stages}
    for s in stages:
        check_environment(s, work / s)
    for s in stages:
        execute(s, work / s, manifests[s])


if __name__ == "__main__":
    try:
        main()
    except (BadZipFile, OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"FAILED: {exc}") from exc
