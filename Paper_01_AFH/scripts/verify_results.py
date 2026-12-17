"""Check frozen inputs, numerical checkpoints and optional full or quick replay."""

import argparse
from pathlib import Path
import json
from afh.context import start
from afh.validation import checkpoints, integrity, locked_config, new_destination
from afh.parity import package_parity, raw_parity
from afh.simulation import quick


def verify(ctx, out: Path | None, audio_only: bool = False) -> None:
    """Audit the selected evidence, optionally saving a separate run report."""
    print("Verified file hashes", integrity(ctx.root), flush=True)
    if ctx.mode == "quick":
        events, maps = quick(ctx)
        print("Demonstration only. Reproduced", len(events), "events and", len(maps), "maps.")
        if out:
            for stem, table in [("events", events), ("maps", maps)]:
                table.assign(mode="quick", evidence=False).to_csv(out / f"demo_{stem}.csv", index=False)
        return
    if ctx.mode == "full":
        stages = ["22"] if audio_only else ctx.config("full")["stages"]
        raw = raw_parity(ctx.full_root, stages)
        print(raw.comparison.value_counts().to_string(), flush=True)
        if out:
            raw.to_csv(out / "parity.csv", index=False)
        if audio_only:
            from afh.metrics import audit_audio

            print("Stage 22 only. Maximum interval/reduction discrepancy", audit_audio(ctx))
            return
        metrics = package_parity(ctx)
        print(json.dumps(metrics, indent=2), flush=True)
        if out:
            (out / "parity.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    result = checkpoints(ctx)
    print("Numerical gates passed", len(result))
    if out:
        result.to_csv(out / "acceptance.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["reference", "quick", "full"], default="reference")
    parser.add_argument("--config", type=Path, help="Corresponding locked mode JSON")
    parser.add_argument("--full-root", type=Path, help="Completed full_suite directory")
    parser.add_argument(
        "--audio-only", action="store_true", help="Check just the full frozen-history Stage 22 replay"
    )
    parser.add_argument("--out", type=Path, help="Fresh directory for verification evidence")
    args = parser.parse_args()
    if args.audio_only and args.mode != "full":
        parser.error("--audio-only needs full mode")
    ctx = start(args.mode, full_root=args.full_root)
    locked_config(ctx, args.config)
    if args.out:
        args.out = new_destination(args.out, ctx.root)
        args.out.mkdir(parents=True)
    verify(ctx, args.out, args.audio_only)


if __name__ == "__main__":
    main()
