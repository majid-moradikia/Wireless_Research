"""Run trusted Paper 01 notebooks in fresh local kernels, or audit executed copies.

Examples (run with the Python environment containing the project dependencies):
    python execute_notebooks.py "notebooks/*.ipynb" --cwd . --output-dir runs/reference
    python execute_notebooks.py "runs/reference/*.ipynb" --check-only --require-png

Each successful check prints one JSON record. Source notebooks and previously
written outputs are never overwritten. Treat the checks as a safeguard against
accidental publication of local paths and secrets, not as a sandbox.
"""

import argparse
import asyncio
import base64
import glob
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter

import nbformat
from nbclient import NotebookClient


class AuditError(ValueError):
    """A publishability or input error with a message safe to include in logs."""


LOCAL_PATH = re.compile(
    r"(?i)(?:file:/+|(?<!\w)[a-z]:[\\/]|\\\\[\w.-]+\\|"
    r"(?<![\w/])/(?:users|home|root|tmp|private|var/folders|mnt|workspace|opt)/)"
)
SECRET = re.compile(
    r"(?i)(?:github_pat_[a-z0-9_]{20,}|gh[pousr]_[a-z0-9]{20,}|sk-[\w-]{24,}|"
    r"-----BEGIN [\w ]*PRIVATE KEY-----|https?://[^/\s@]+:[^/\s@]+@|"
    r"(?:authorization:\s*bearer\s+|(?:password|api[_-]?key|access[_-]?token)"
    r"\s*['\"]?\s*[:=]\s*['\"]?)[\w./+-]{8,})"
)


def portable(value, label):
    """Scan textual notebook fields without echoing potentially sensitive matches."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in ("image/png", "image/jpeg"):
                portable(item, label)
    elif isinstance(value, list):
        for item in value:
            portable(item, label)
    elif isinstance(value, str):
        if LOCAL_PATH.search(value) or SECRET.search(value):
            raise AuditError(f"{label} contains a local path or possible credential")


def audit(book, mode, require_png):
    """Check sequential execution, output integrity and portable content."""
    nbformat.validate(book)
    portable(book.metadata, "notebook metadata")
    if book.metadata.get("paper01_mode", mode) != mode:
        raise AuditError("recorded execution mode differs from the requested mode")
    counts = dict(code=0, markdown=0, outputs=0, png=0, png_bytes=0)
    for index, cell in enumerate(book.cells, 1):
        label = f"cell {index}"
        portable(cell, label)
        if cell.cell_type == "markdown":
            counts["markdown"] += 1
        if cell.cell_type != "code" or not cell.source.strip():
            continue
        counts["code"] += 1
        if cell.execution_count != counts["code"]:
            raise AuditError(f"{label} is unexecuted or out of sequence")
        for output in cell.outputs:
            counts["outputs"] += 1
            if output.output_type == "error":
                raise AuditError(f"{label} contains an execution error")
            if output.get("execution_count", cell.execution_count) != cell.execution_count:
                raise AuditError(f"{label} has a stale result counter")
            png = output.get("data", {}).get("image/png")
            if png is not None:
                raw = base64.b64decode("".join(png.split()), validate=True)
                if not raw.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR") or not raw.endswith(
                    b"IEND\xaeB\x60\x82"
                ):
                    raise AuditError(f"{label} has an invalid embedded PNG")
                counts["png"] += 1
                counts["png_bytes"] += len(raw)
    if not counts["code"] or not counts["outputs"]:
        raise AuditError("expected executed code with saved outputs")
    if require_png and not counts["png"]:
        raise AuditError("expected an embedded PNG")
    return counts


def run(book, source, args, scratch):
    """Use a dedicated kernelspec so installed user kernels cannot change Python."""
    from jupyter_client import AsyncKernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    spec = scratch / "kernels" / "python3"
    spec.mkdir(parents=True)
    kernel = dict(
        argv=[sys.executable, "-B", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        display_name="Python 3",
        language="python",
    )
    (spec / "kernel.json").write_text(json.dumps(kernel), encoding="utf-8")
    manager = KernelSpecManager(kernel_dirs=[str(spec.parent)], ensure_native_kernel=False)
    km = AsyncKernelManager(
        kernel_name="python3", kernel_spec_manager=manager, connection_file=str(scratch / "connection.json")
    )

    # Child processes get isolated runtime/configuration directories. Avoid
    # forwarding common credential variables or the parent's import search path.
    env = {
        k: v
        for k, v in os.environ.items()
        if not re.search(r"TOKEN|PASSWORD|SECRET|API_KEY|^GIT_|^GITHUB_|^JUPYTER", k, re.I)
    }
    cwd = args.cwd or source.parent
    env.update(
        PAPER01_MODE=args.mode,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(map(str, [cwd, *args.python_path])),
    )
    for key in (
        "JUPYTER_RUNTIME_DIR",
        "JUPYTER_CONFIG_DIR",
        "JUPYTER_DATA_DIR",
        "IPYTHONDIR",
        "MPLCONFIGDIR",
    ):
        directory = scratch / key.lower()
        directory.mkdir()
        env[key] = str(directory)
    book.metadata.pop("widgets", None)
    book.metadata.paper01_mode = args.mode
    for cell in book.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
    client = NotebookClient(
        book,
        km=km,
        timeout=args.timeout,
        force_raise_errors=True,
        record_timing=False,
        store_widget_state=False,
    )
    # An explicitly supplied kernel manager requires explicit cleanup.
    client.execute(cwd=str(cwd), env=env, cleanup_kc=True)
    if args.mode == "quick":
        for cell in book.cells:
            if cell.cell_type == "code" and cell.outputs:
                cell.outputs.insert(
                    0,
                    nbformat.v4.new_output(
                        "stream",
                        name="stdout",
                        text="QUICK  |  Demonstration only. Study comparisons use saved references.\n",
                    ),
                )


def resolve_inputs(patterns):
    """Return unique inputs in argument order, sorting wildcard matches."""
    paths = {}
    for pattern in patterns:
        matches = [pattern] if Path(pattern).is_file() else sorted(glob.glob(pattern, recursive=True))
        if not matches:
            raise AuditError("a notebook path or glob matched no files")
        for path in map(Path, matches):
            if path.suffix.lower() != ".ipynb" or not path.is_file():
                raise AuditError("all inputs must be notebook files")
            paths[path.resolve()] = None
    return list(paths)


def main():
    """Execute or inspect each notebook independently and log aggregate counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="notebook paths or quoted globs")
    parser.add_argument("--cwd", type=Path, help="kernel working directory (default notebook folder)")
    parser.add_argument(
        "--python-path",
        type=Path,
        action="append",
        default=[],
        help="additional import directory, repeat as needed",
    )
    parser.add_argument("--mode", choices=("reference", "quick", "full"), default="reference")
    parser.add_argument("--check-only", action="store_true", help="validate saved outputs without execution")
    parser.add_argument("--require-png", action="store_true", help="require a figure in each notebook")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("executed"), help="destination for fresh copies"
    )
    parser.add_argument("--timeout", type=int, default=1800, help="timeout per cell in seconds")
    args = parser.parse_args()
    inputs = resolve_inputs(args.paths)
    if not args.check_only:
        args.cwd = args.cwd.resolve() if args.cwd else None
        args.python_path = [p.resolve() for p in args.python_path]
        if any(p and not p.is_dir() for p in (args.cwd, *args.python_path)):
            raise AuditError("kernel working directory or Python path is missing")
        args.output_dir = args.output_dir.resolve()
        from afh.context import project_root

        ref = (project_root() / "results/reference").resolve()
        if ref == args.output_dir or ref in args.output_dir.parents:
            raise AuditError("choose a destination outside the reference archive")
        targets = {args.output_dir / path.name for path in inputs}
        if len(targets) != len(inputs) or any(t.exists() for t in targets):
            raise AuditError("destination filename collision, choose a fresh output directory")
        args.output_dir.mkdir(parents=True, exist_ok=True)

    total = perf_counter()
    for path in inputs:
        start = perf_counter()
        print(f"Checking {path.name}" if args.check_only else f"Executing {path.name}", flush=True)
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        if not args.check_only:
            with tempfile.TemporaryDirectory(dir=args.output_dir) as work:
                run(book, path, args, Path(work))
        metrics = audit(book, args.mode, args.require_png)
        if not args.check_only:
            data = nbformat.writes(book)
            if audit(nbformat.reads(data, as_version=4), args.mode, args.require_png) != metrics:
                raise AuditError("serialized notebook did not preserve all outputs")
            with (args.output_dir / path.name).open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(data + "\n")
        print(
            json.dumps(
                dict(name=path.name, mode=args.mode, seconds=round(perf_counter() - start, 3), **metrics)
            ),
            flush=True,
        )
    print(f"PASS {len(inputs)} notebooks in {perf_counter() - total:.3f} s", flush=True)


if __name__ == "__main__":
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        main()
    except AuditError as exc:
        sys.exit(f"FAIL {exc}")
    except Exception as exc:
        # Tracebacks and failed cell output can include private paths and tokens.
        sys.exit(f"FAIL {type(exc).__name__} while processing the indicated notebook")
