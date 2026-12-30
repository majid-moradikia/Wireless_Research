"""Select an explicit evidence source without changing the process working directory."""

from dataclasses import dataclass
from pathlib import Path
import json
import os
import re
import pandas as pd


def project_root(start_dir: Path | None = None) -> Path:
    """Locate the checkout from its root or any notebook directory.

    The package is installed in editable mode. Data remain in the checkout.
    For example, project_root(Path('notebooks')) finds the enclosing paper.
    """
    for location in ((start_dir or Path.cwd()).resolve(), Path(__file__).resolve().parent):
        for folder in (location, *location.parents):
            if (folder / "configs/pilot.json").is_file() and (folder / "src/afh").is_dir():
                return folder
            if (folder / "Paper_01_AFH/configs/pilot.json").is_file():
                return folder / "Paper_01_AFH"
    raise FileNotFoundError("Run from within the Paper_01_AFH checkout.")


@dataclass(frozen=True)
class Context:
    """Paths and display mode for one independent notebook or script run."""

    root: Path
    mode: str
    full_root: Path | None = None

    def table_path(self, stem: str) -> Path:
        """Resolve e.g. 21A_sessions to the selected verified or regenerated CSV."""
        if not re.fullmatch(r"(?:20[BC]?|21A|22)_[a-zA-Z0-9_]+", stem):
            raise ValueError(stem)
        if self.mode == "full":
            if self.full_root is None:
                raise ValueError("Set PAPER01_FULL_ROOT to a completed full_suite output.")
            stage, name = stem.split("_", 1)
            return self.full_root / f"run_{stage}" / stage / "rerun" / f"{name}.csv"
        return self.root / "results/reference/tables" / f"{stem}.csv"

    def table(self, stem: str) -> pd.DataFrame:
        """Load a new table at the original binary64 precision, without mutable caching."""
        return pd.read_csv(self.table_path(stem), float_precision="round_trip")

    def config(self, stem: str) -> dict:
        """Return a fresh mapping of the named locked JSON configuration."""
        if not re.fullmatch("[A-Za-z0-9_]+", stem):
            raise ValueError(stem)
        return json.loads((self.root / "configs" / f"{stem}.json").read_text(encoding="utf-8"))


def start(mode: str | None = None, root: Path | None = None, full_root: Path | None = None) -> Context:
    """Create a per-notebook context. No import runs a simulation or downloads data.

    Example: ctx = start('reference'). Full mode consumes the full-suite output
    after successful execution. Quick mode keeps published comparison tables
    explicitly separate from the computations on demonstration fixtures.
    """
    mode = mode or os.environ.get("PAPER01_MODE", "reference")
    labels = {
        "reference": "Verified archive tables and reproducible worked examples",
        "quick": "Demonstration only. Study tables shown for comparison are frozen references.",
        "full": "Regenerated study tables plus fixed inputs and teaching examples",
    }
    if mode not in labels:
        raise ValueError(f"Unknown mode {mode!r}")
    path = full_root or os.environ.get("PAPER01_FULL_ROOT")
    if mode == "full" and not path:
        raise ValueError("Full mode requires PAPER01_FULL_ROOT. Run scripts/run_all.py --mode full first.")
    print(f"{mode.upper()}  |  {labels[mode]}")
    return Context(project_root(root), mode, Path(path).resolve() if path else None)
