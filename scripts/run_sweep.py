"""Run a methods x seeds matrix on one setup, skipping finished runs and impossible pairs.

    python scripts/run_sweep.py --setup mock                         # every method, seed 0
    python scripts/run_sweep.py --setup tinker_dev --seeds 0 1 2 --methods none penalty tct
    python scripts/run_sweep.py --setup tinker_dev --workers 4      # runs in parallel processes

Each run is a separate process, so one failure does not take the sweep down, and the sweep
can be re-invoked to resume. Afterwards: ``python scripts/summarize_results.py runs/<setup>``.
"""

import argparse
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tct.config import compose_config
from tct.interventions.base import build_intervention


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", required=True)
    parser.add_argument("--methods", nargs="*", default=None, help="default: every file in configs/methods")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="rerun even if summary.json exists")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    if args.methods:  # argparse hands trailing key=value overrides to --methods; give them back
        args.overrides += [m for m in args.methods if "=" in m]
        args.methods = [m for m in args.methods if "=" not in m]
    methods = args.methods or sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(ROOT, "configs/methods/*.yaml")))
    jobs = []
    for method in methods:
        cfg = compose_config(args.setup, method, args.overrides)
        if build_intervention(cfg.get("intervention")).needs_routing and cfg["backend"]["type"] == "tinker":
            print(f"skip {method}: gradient routing needs two adapters, which Tinker does not offer (use a local setup)")
            continue
        for seed in args.seeds:
            run_dir = os.path.join(cfg.get("output_dir", "runs"), f"{cfg['name']}_seed{seed}")
            if os.path.exists(os.path.join(run_dir, "summary.json")) and not args.force:
                print(f"done {cfg['name']} seed {seed}")
                continue
            jobs.append((cfg["name"], seed, [sys.executable, os.path.join(ROOT, "scripts/run_experiment.py"), "--setup", args.setup,
                                              "--method", method, "--seed", str(seed), *args.overrides], run_dir))

    def run(job) -> tuple[str, int, int]:
        name, seed, command, run_dir = job
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "stdout.log"), "w") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        print(f"{'ok  ' if code == 0 else 'FAIL'} {name} seed {seed}  ({run_dir}/stdout.log)", flush=True)
        return name, seed, code

    print(f"{len(jobs)} runs to do with {args.workers} worker(s)")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = [r for r in pool.map(run, jobs) if r[2] != 0]
    if failed:
        sys.exit(f"{len(failed)} run(s) failed")


if __name__ == "__main__":
    main()
