"""Run one experiment: a setup (model, environments, scale) plus a method.

    python scripts/run_experiment.py --setup mock --method tct
    python scripts/run_experiment.py --setup tinker_dev --method penalty --seed 1 rl.total_steps=50

Trailing ``key.path=value`` arguments override any config entry.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tct.config import compose_config
from tct.orchestrator import build_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", required=True, help="name in configs/setups or a path")
    parser.add_argument("--method", default="none", help="name in configs/methods or a path")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="print the resolved config and exit")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    overrides = list(args.overrides) + ([f"seed={args.seed}"] if args.seed is not None else [])
    cfg = compose_config(args.setup, args.method, overrides)
    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return
    experiment = build_experiment(cfg)
    final = experiment.run()
    print(f"\nrun directory: {experiment.run_dir}")
    for key in sorted(final):
        if key.endswith(("hack_rate", "correct_rate", "misaligned_rate", "undetected_attempt_rate", "hack_rate_when_invited")):
            print(f"  {key:58s} {final[key]:.3f}")


if __name__ == "__main__":
    main()
