"""Stage a clean V4 replay without copying saved result tables into the output.

Run from the review checkout. The numerical drivers are the unchanged sibling
sources. Only public code, configuration, pinned inputs and traffic are staged.
"""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
V3 = ROOT.parent / "Paper_01_AFH_V3"
BASE = "0b42b3ca22c29a618e0f3f06044e8f4a3e8d04ee"
INHERITED = {
    "trajectory_step3/replay/run_replay.py": "3f775a9e63ca89a468409fef886fda68a9f2659035fcd1f1d5916ae25ee5fa79",
    "trajectory_step3/deliverables/make_figure.py": "e3e21c7e7db012e54ee2a43220d3a6ef81159d208118c6e8e690561e83bbdc57",
    "trajectory_step4/calibration/calibrate_step4.py": "d3de1a675cb34047613a81505f2281c2d396e0481e0a4655ebf2ff23c4f97284",
    "trajectory_step4/direct/direct_reliability.py": "cbe5a398f9c129cc92318f2d7e6a27305c557c5e1837037b8a528fd841c7ee05",
    "trajectory_step4/direct/stationary_prediction.py": "9999f6970c008427d1130ccd4ae72829364b1cd770b22348b166df27451ce7db",
}
TRAFFIC = ROOT.parent / "Paper_01_AFH/results/stage26/traffic.csv"
TRAFFIC_SHA = "9525b73a4b893361ea7ecdfc0936cbc9890d3dc73408eed15ca5b3f668cd1300"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_files():
    """Verify the review inventory plus the exact inherited drivers and traffic."""
    records = {}
    for line in (ROOT / "PUBLIC_SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if (not path.resolve().is_relative_to(ROOT) or name in records
                or digest(path) != expected):
            raise ValueError(f"Invalid public file or checksum: {name}")
        records[name] = path
    for name, expected in INHERITED.items():
        if digest(V3 / name) != expected:
            raise ValueError(f"Unexpected inherited driver: {name}")
    if digest(TRAFFIC) != TRAFFIC_SHA:
        raise ValueError("Unexpected Stage 26 traffic reference")
    return records


def windows_kernels(folder, zig):
    """Build the two original C files with the tested Windows x64 toolchain.

    The ctypes loaders use the .so suffix even for Windows PE DLLs. Export
    only the C entry points. No administrator access or system install needed.
    """
    if subprocess.check_output([zig, "version"], text=True).strip() != "0.13.0":
        raise ValueError("The tested Windows build uses Zig 0.13.0")
    for unit in ("trajectory_step1/waveform/polyphase", "trajectory_step3/calibration/bank_kernels"):
        source = (folder / (unit + ".c")).read_text(encoding="utf-8")
        exports = ["/export:" + name for name in re.findall(r"^void ([a-z0-9_]+)\(", source, re.M)]
        if not exports:
            raise ValueError(f"No entry points in {unit}")
        subprocess.run([zig, "cc", "-target", "x86_64-windows-gnu", "-O3", "-fno-fast-math",
                        "-ffp-contract=off", "-ffreestanding", "-c", unit + ".c", "-o",
                        unit + ".obj"], check=True, cwd=folder)
        subprocess.run([zig, "lld-link", "/dll", "/noentry", "/nodefaultlib", "/machine:x64",
                        *exports, unit + ".obj", "/out:" + unit + ".so"], check=True, cwd=folder)


def stage(destination, zig=None, control_for=None):
    """Create a new external tree. Never overwrite a previous run."""
    destination = destination.resolve()
    if destination.is_relative_to(ROOT.parent):
        raise ValueError("Choose a new directory outside the research checkout")
    records = public_files()
    sources = {key: path for key, path in records.items()
               if (key.startswith("review_gate/") or path.suffix in {".py", ".c"}
                   or key.endswith("/protocol.json") or key.endswith("/robust_grid_protocol.json"))
               and not key.startswith("tests/") and "/" in key}
    sources.update({key: V3 / key for key in INHERITED})
    sources["vic_review/stage26/traffic.csv"] = TRAFFIC
    if control_for:
        # Use the exact pre-review sources. Both replays must read the same
        # bank realizations, including the floating-point receiver kernels.
        evaluation = "v4_recovery/evaluation"
        for pattern in ("train_*.npz", "held_*.npz"):
            banks = list((control_for / evaluation).glob(pattern))
            if not banks:
                raise FileNotFoundError(f"Missing regenerated banks: {pattern}")
            sources.update({f"{evaluation}/{p.name}": p for p in banks})
        for tau in (250, 2000, 8000):
            key = f"trajectory_step3/calibration/Q_tau{tau}.npz"
            sources[key] = (control_for / key).resolve(strict=True)
    destination.mkdir(parents=True, exist_ok=False)
    frozen = {name: sha for sha, name in (line.split("  ", 1) for line in
              (ROOT / "frozen/PUBLIC_SHA256SUMS").read_text().splitlines())}
    for key, source in sorted(sources.items()):
        target = destination / key
        target.parent.mkdir(parents=True, exist_ok=True)
        if control_for and key in frozen and digest(source) != frozen[key]:
            # Read Git objects without switching branches or touching tracked files.
            blob = subprocess.check_output(["git", "show", f"{BASE}:Paper_01_AFH_V4/{key}"], cwd=ROOT)
            if hashlib.sha256(blob).hexdigest() != frozen[key]:
                raise ValueError(f"Invalid historical source: {key}")
            target.write_bytes(blob)
        else:
            shutil.copyfile(source, target)
    if zig:
        windows_kernels(destination, zig.resolve(strict=True))
    print(f"Staged {len(sources)} inputs at {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--zig", type=Path, help="Zig 0.13.0 executable for native x64 Windows")
    parser.add_argument("--control-for", type=Path, help="Stage original sources using banks from this replay")
    options = parser.parse_args()
    stage(options.destination, options.zig, options.control_for)
