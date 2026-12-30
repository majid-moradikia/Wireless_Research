"""Side-by-side comparisons for the authenticated full suite, including raw arrays."""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


def digest(path: Path) -> str:
    """Stream a file, keeping peak memory independent of archive size."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raw_parity(root: Path, stages: list[str]) -> pd.DataFrame:
    """Check regenerated payloads and frame histories against the unpacked originals.

    Compare all study CSVs, ignoring only named timing fields and the optional
    external r38 lookup. Compare NPZ contents independent of ZIP metadata.
    Binary PCM, native packets, flags, floating paths and sampled masks are exact
    on the reference build. Fail on the first unexpected difference.
    """
    rows = []
    timing = {"runtime.csv", "runtime_recorded.csv", "assessment_runtime.csv"}
    for stage in stages:
        folder = root / ("run_" + stage) / stage
        baseline = folder / "results"
        if not baseline.is_dir():
            raise FileNotFoundError(baseline)
        for a in sorted(baseline.rglob("*")):
            if a.suffix not in {".csv", ".npz", ".wav", ".npy", ".bin"} or a.name in timing:
                continue
            rel = a.relative_to(baseline)
            b = folder / "rerun" / rel
            ha, hb = digest(a), digest(b)
            outcome = "byte exact"
            if a.suffix == ".npz" and ha != hb:
                with np.load(a, allow_pickle=False) as z, np.load(b, allow_pickle=False) as w:
                    if set(z) != set(w):
                        raise ValueError(f"Changed array keys in {rel}")
                    for k in z:
                        np.testing.assert_array_equal(z[k], w[k], strict=True, err_msg=f"{rel}/{k}")
                outcome = "array exact"
            elif ha != hb:
                labels = {
                    ("20", "scores.csv"): ["elapsed_s"],
                    ("21A", "decisions.csv"): ["lookup_us", "selection_us", "assessment_us"],
                    ("21A", "fallbacks.csv"): ["lookup_us", "selection_us", "assessment_us"],
                    ("20", "source_comparison.csv"): ["r38_member", "r38_sha256", "byte_identical"],
                }
                fields = labels.get((stage, a.name))
                if fields is None:
                    raise ValueError(f"Stage {stage} {rel} bytes differ")
                x, y = (pd.read_csv(f, dtype=str, keep_default_na=False) for f in (a, b))
                pd.testing.assert_frame_equal(x.drop(columns=fields), y.drop(columns=fields, errors="ignore"))
                outcome = "exact excluding " + ", ".join(fields)
            rows.append(
                dict(stage=stage, artifact=rel.as_posix(), original=ha, regenerated=hb, comparison=outcome)
            )
    return pd.DataFrame(rows)


def package_parity(ctx) -> dict:
    """Replay static and chronological choices with the readable package.

    Regenerate every distinct ordered event score in both forecast models.
    Return comparisons of reimplemented functions with the pinned drivers.
    """
    from .simulation import verify_kernels
    from .optimization import verify_static
    from .controller import verify_schedule
    from .metrics import audit_audio

    def out(stage):
        return ctx.full_root / f"run_{stage}" / stage / "rerun"

    scores = verify_kernels(ctx, out("20B"))
    return {
        **verify_static(out("20B"), out("20C")),
        **verify_schedule(out("21A")),
        "max_score_error": float(scores.max_abs_error.max()),
        "ordered_tuples": int(scores.tuples.max()),
        "audio_max_error": audit_audio(ctx),
    }
