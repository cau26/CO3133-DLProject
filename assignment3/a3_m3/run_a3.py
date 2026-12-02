#!/usr/bin/env python
"""Command-line entry point for the A3 experiment."""

import argparse
import fcntl
import hashlib
from pathlib import Path
import tempfile
from a3.common import BASE, context


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["prepare", "extract", "train", "evaluate", "analyze", "report", "all"]
    )
    p.add_argument(
        "--repo",
        default=str(BASE.parents[1]),
        help="Repository root with original M1 splits and tables",
    )
    p.add_argument(
        "--work", default="/content/upmc", help="Local disk for images and temporary arrays"
    )
    p.add_argument(
        "--state", default=str(BASE / "work"), help="Persistent parent for cache and outputs"
    )
    p.add_argument("--archive", help="Optional path to original UPMC-Food-101.zip")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--smoke", action="store_true", help="200 rows/split; validation-only scoring")
    p.add_argument(
        "--skip-benchmark", action="store_true", help="Analyze errors without timing encoders"
    )
    args = p.parse_args()
    c = context(args)
    c.work.mkdir(parents=True, exist_ok=True)
    c.out.mkdir(parents=True, exist_ok=True)
    from a3.data import prepare
    from a3.features import extract
    from a3.train import train
    from a3.evaluate import evaluate
    from a3.analysis import analyze
    from a3.report import report

    stages = dict(
        prepare=prepare,
        extract=extract,
        train=train,
        evaluate=evaluate,
        report=report,
        analyze=lambda ctx: analyze(ctx, measure=not args.skip_benchmark),
    )
    print(f"run_id={c.run_id} mode={'smoke' if c.smoke else 'full'} stage={args.stage}", flush=True)
    # Serialize CLI invocations that share one state folder on this machine.
    key = hashlib.sha256(str(Path(args.state).resolve()).encode()).hexdigest()[:24]
    with (Path(tempfile.gettempdir()) / f"a3-{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in stages if args.stage == "all" else [args.stage]:
            stages[name](c)
    print(f"output_dir={c.out}", flush=True)


if __name__ == "__main__":
    main()
