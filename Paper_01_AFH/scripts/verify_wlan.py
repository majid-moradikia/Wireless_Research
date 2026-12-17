"""Read-only check of the optional local NIST WLAN profiles against the retained digests."""

from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import file_digest
from pathlib import Path


def check_profiles(directory: Path) -> None:
    """Verify original compressed streams, header and row counts without exposing user IDs.

    Supply a private directory containing the three original *.csv.gz files.
    No raw data are written. This check is separate from the synthetic study.
    """
    paper = Path(__file__).resolve().parents[1]
    if not directory.is_dir():
        raise ValueError("Provide the directory containing the three NIST files.")
    with (paper / "data/sources.csv").open(encoding="utf-8", newline="") as stream:
        records = [r for r in csv.DictReader(stream) if r["class"] == "WLAN"]
    if len(records) != 3:
        raise ValueError("Expected three WLAN records.")
    for row in records:
        name = row["file"]
        path = (directory / name).resolve()
        if path.parent != directory.resolve() or paper.parent in path.parents:
            raise ValueError("Keep the optional WLAN profiles in a directory outside Git.")
        if not path.is_file():
            raise ValueError(f"Missing profile {name}")
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != int(row["bytes"]) or digest != row["sha256"]:
            raise ValueError(f"Original compressed bytes differ for {name}")
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
            csv_rows = csv.reader(stream)
            fields = next(csv_rows)
            if not {"Start Time", "Duration", "Power"}.issubset(fields):
                raise ValueError(f"Incomplete fields for {name}")
            count = sum(1 for _ in csv_rows)
        if count != int(row["rows"]):
            raise ValueError(f"Unexpected record count for {name}")
        print(f"PASS {name} | {count} rows | SHA-256 {digest}")


def main() -> None:
    """Read a local path from the command line, with no download or output files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory",
        type=Path,
        required=True,
        help="Private folder outside the checkout containing the three profiles",
    )
    args = parser.parse_args()
    try:
        check_profiles(args.directory)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
