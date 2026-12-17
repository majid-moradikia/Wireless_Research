"""Verify local Paper 01 ZIPs, or explicitly fetch an approved private release.

The default path is entirely offline and read-only. Verification binds the CSV
inventory to independently pinned v1 names and hashes before reading any ZIP.
Nothing is extracted, imported from the ZIPs or executed during verification.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
from zipfile import BadZipFile

if __package__:
    from .reproduce_archives import ARCHIVES, locate, require, verify
else:
    from reproduce_archives import ARCHIVES, locate, require, verify

PAPER = Path(__file__).resolve().parents[1]
MANIFEST = PAPER / "results/reference/manifests/archives.csv"
REPO = "majid-moradikia/Wireless_Research"
HOST_REPO = "github.com/" + REPO


def inventory() -> list[dict[str, str]]:
    """Pin every stage and filename before using manifest entries as literal patterns."""
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require([r["stage"] for r in rows] == list(ARCHIVES), "Unexpected stage inventory")
    for row in rows:
        stage = row["stage"]
        label, digest = ARCHIVES[stage]
        expected = f"Paper01_Stage{stage}_{label}_Results_v1.zip"
        require(
            row["archive"] == expected and row["sha256"] == digest,
            f"Manifest name or digest conflict for {stage}",
        )
        require(
            int(row["members"]) > 0 and int(row["bytes"]) > 0, f"Invalid size or member count for {stage}"
        )
    return rows


def verify_local(root: Path, rows: list[dict[str, str]]) -> None:
    """Require one copy per stage, exact size/hash, member count and internal digests."""
    require(root.is_dir(), "Provide the directory holding the five original archives")
    for row in rows:
        stage = row["stage"]
        path = locate(root, stage)
        require(path.stat().st_size == int(row["bytes"]), f"Size mismatch for {stage}")
        # The shared verifier reads each member to EOF, enforcing the ZIP CRC.
        entries = verify(stage, path)
        require(len(entries) == int(row["members"]), f"Member count mismatch for {stage}")
    print(f"Verified {len(rows)} archives, {sum(int(r['members']) for r in rows)} members")


def gh(*arguments: str) -> str:
    """Use the caller's configured GitHub CLI without exposing tokens or signed URLs."""
    result = subprocess.run(["gh", *arguments], capture_output=True, text=True, encoding="utf-8")
    require(
        result.returncode == 0, "GitHub CLI failed. Check authentication, private access, tag and assets."
    )
    return result.stdout


def download(root: Path, tag: str, rows: list[dict[str, str]]) -> None:
    """Fetch only the five exact published assets into a new private local directory."""
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,119}", tag)
        and ".." not in tag
        and "//" not in tag
        and not tag.endswith("/"),
        "Supply an explicit approved release tag",
    )
    require(not root.exists() and not root.is_symlink(), "Download requires a new directory")
    require(not root.resolve().is_relative_to(PAPER.parent), "Store ZIPs outside the checkout")
    gh("auth", "status", "--hostname", "github.com")
    repo = json.loads(gh("repo", "view", HOST_REPO, "--json", "nameWithOwner,visibility"))
    require(
        repo["nameWithOwner"] == REPO and repo["visibility"] == "PRIVATE",
        "Repository identity or privacy check failed",
    )
    release = json.loads(gh("release", "view", tag, "--repo", HOST_REPO, "--json", "tagName,isDraft,assets"))
    require(
        release["tagName"] == tag and not release["isDraft"],
        "Expected a published release for the supplied tag",
    )
    assets = {item["name"]: item["size"] for item in release["assets"]}
    patterns = []
    for row in rows:
        name = row["archive"]
        require(assets.get(name) == int(row["bytes"]), f"Missing or wrong-size asset {name}")
        patterns.extend(["--pattern", name])
    # Never clobber existing files, including after an interrupted transfer.
    root.mkdir(parents=True, exist_ok=False)
    gh("release", "download", tag, "--repo", HOST_REPO, "--dir", str(root.resolve()), *patterns)


def main() -> None:
    """Network access requires explicit opt-in and a separately approved release tag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archives",
        type=Path,
        required=True,
        help="Local ZIP collection or a new external folder for download",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Explicitly retrieve a private release using an authenticated gh CLI",
    )
    parser.add_argument("--tag", help="Exact approved release tag, only with --download")
    args = parser.parse_args()
    if args.download != (args.tag is not None):
        parser.error("Use --download and --tag together, or neither for offline verification")
    try:
        rows = inventory()
        if args.download:
            download(args.archives, args.tag, rows)
        verify_local(args.archives, rows)
    except (ValueError, KeyError, OSError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
