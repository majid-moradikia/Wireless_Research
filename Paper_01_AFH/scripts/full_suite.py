"""Run the pinned evidence pipeline in isolated, fresh per-stage directories."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
import time
import psutil
from reproduce_archives import ARCHIVES, protect_reference


def run(archives: Path, out: Path, stages: list[str]) -> None:
    """Measure process-tree working set and runtime, retaining complete private logs.

    Working set is a sampled sum of resident bytes including child processes.
    Shared pages can be counted twice. Runtime includes extraction and audit.
    Each stage uses its own verified frozen inputs, so failures remain isolated.
    """
    protect_reference(out)
    out.mkdir(parents=True, exist_ok=False)
    failed = []
    with (out / "execution.csv").open("x", encoding="utf-8", newline="") as report:
        summary = csv.writer(report)
        summary.writerow(["stage", "exit_code", "wall_seconds", "peak_tree_rss_mib"])
        for stage in stages:
            cmd = [
                sys.executable,
                "-B",
                "-u",
                str(Path(__file__).with_name("reproduce_archives.py")),
                "--stage",
                stage,
                "--archives",
                str(archives.resolve()),
                "--execute",
                "--work",
                str(out.resolve() / ("run_" + stage)),
            ]
            print("Running Stage", stage, flush=True)
            start = time.perf_counter()
            peak = 0
            with (out / (stage + ".log")).open("xb") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                parent = psutil.Process(proc.pid)
                while proc.poll() is None:
                    try:
                        children = [parent] + parent.children(recursive=True)
                        peak = max(peak, sum(p.memory_info().rss for p in children))
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                    time.sleep(0.35)
            row = [stage, proc.returncode, round(time.perf_counter() - start, 3), round(peak / 2**20, 2)]
            print("Stage, exit, seconds, MiB", row, flush=True)
            summary.writerow(row)
            report.flush()
            if proc.returncode:
                failed.append(stage)
    if failed:
        raise SystemExit("Read the retained stage logs for " + ", ".join(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=[*ARCHIVES, "all"], default="all")
    args = parser.parse_args()
    run(args.archives, args.out, list(ARCHIVES) if args.stage == "all" else [args.stage])
