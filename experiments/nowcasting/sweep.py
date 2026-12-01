"""Run every reported nowcasting configuration for one model.

    python -m experiments.nowcasting.sweep --model chronos2

The configurations come from the run registry, so a sweep produces exactly the runs the reported
tables read and nothing else. Each is skipped when its manifest is already there, so an
interrupted sweep resumes by being started again, and a failure is reported and stepped over
rather than ending the sweep.

One model per invocation: the models have incompatible dependencies and live in separate
environments.
"""

import argparse
import time
import traceback

from utils import datasets, models
from experiments.nowcasting import run as runner
from experiments.nowcasting import runs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=tuple(models.ADAPTERS))
    parser.add_argument("--cases", nargs="*", default=None, choices=tuple(datasets.TEST_CASES),
                        help="restrict to these test cases")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="list the configurations only")
    args = parser.parse_args()

    jobs = [(case, run, seed) for case, run, seed in runs.reported_jobs()
            if run.model == args.model and (args.cases is None or case in args.cases)]

    done = failed = 0
    for case, run, seed in jobs:
        tag = f"{case} | {run.variant} | L{run.delimiter} | seed {seed}"
        if args.dry_run:
            print(f"  {tag}")
            continue
        started = time.time()
        try:
            runner.run(run.model, run.variant, case, run.delimiter, seed,
                       device=args.device, force=args.force)
            done += 1
            print(f"done: {tag} ({time.time() - started:.0f}s)")
        except Exception:
            failed += 1
            print(f"FAILED: {tag}")
            traceback.print_exc()

    print(f"\n{len(jobs)} configuration(s) for {args.model}"
          + ("" if args.dry_run else f": {done} finished, {failed} failed"))


if __name__ == "__main__":
    main()
