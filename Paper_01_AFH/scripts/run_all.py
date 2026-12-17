"""Run Paper 01 offline in a new directory. Only full mode launches original drivers."""

import argparse
import json
from pathlib import Path
import time
from afh.context import project_root, start
from afh.validation import integrity, locked_config, new_destination
from verify_results import verify


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["reference", "quick", "full"])
    parser.add_argument(
        "--config", type=Path, help="Optional explicit path to the matching locked mode configuration"
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory outside frozen inputs")
    parser.add_argument("--archives", type=Path, help="Private root containing original v1 result ZIPs")
    parser.add_argument(
        "--stage", choices=["all", "22"], default="all", help="22 runs only the frozen-history audio workload"
    )
    args = parser.parse_args()
    if args.mode == "full" and not args.archives:
        parser.error("Full mode requires --archives")
    if args.mode != "full" and (args.stage != "all" or args.archives):
        parser.error("Only full runs accept archives or --stage 22")
    began = time.perf_counter()
    root = project_root()
    target = new_destination(args.out, root)
    ctx = start(args.mode, root=root, full_root=target / "suite" if args.mode == "full" else None)
    integrity(root)
    config = locked_config(ctx, args.config)
    target.mkdir(parents=True)
    (target / "mode.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if args.mode == "full":
        from full_suite import run

        run(args.archives, ctx.full_root, config["stages"] if args.stage == "all" else ["22"])
    verify(ctx, target, args.stage == "22")
    if args.mode != "quick" and args.stage == "all":
        from afh.visualization import export

        figures = export(ctx, target / "figures")
        print("Exported series and plots", len(figures))
    record = dict(mode=ctx.mode, stage=args.stage, seconds=round(time.perf_counter() - began, 3), exit_code=0)
    (target / "completed.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("PASS", record)


if __name__ == "__main__":
    main()
