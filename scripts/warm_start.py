"""Warm-start a pretrained-only model so it can follow the task format (see tct/warm_start.py).

    python scripts/warm_start.py --setup tinker_base --steps 150
    python scripts/warm_start.py --setup local_base --steps 150 --out runs/local_base/warm_start

Prints the values to paste into the setup file (backend.resume_from and, on Tinker,
backend.reference_model_path). This is a training job: it is not run by the test suite.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tct.backends.base import OptimConfig
from tct.config import compose_config
from tct.envs.problems import load_builtin_problems, load_leetcode_problems
from tct.orchestrator import build_backend
from tct.warm_start import build_warm_start_examples, run_warm_start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", required=True)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--examples", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--problems", choices=["leetcode_easy", "builtin"], default="leetcode_easy")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = compose_config(args.setup)
    backend_spec = {k: v for k, v in cfg["backend"].items() if k not in ("resume_from", "reference_model_path")}
    backend = build_backend(backend_spec, cfg.get("seed", 0))
    problems = load_builtin_problems() if args.problems == "builtin" else load_leetcode_problems("train", difficulties=("easy",))
    examples = build_warm_start_examples(problems, args.examples)
    losses = run_warm_start(backend, examples, args.steps, args.batch_size, OptimConfig(learning_rate=args.learning_rate))
    print(f"warm start done: first loss {losses[0]:.3f}, last loss {losses[-1]:.3f}")
    out = args.out or os.path.join(cfg.get("output_dir", "runs"), "warm_start")
    state = backend.save_checkpoint(out)
    print(f"backend.resume_from: {state}")
    if hasattr(backend, "save_sampler_weights"):
        print(f"backend.reference_model_path: {backend.save_sampler_weights('warm-start-reference')}")
    else:
        print("local backend: the reference view is the bare base model; set character.teacher_view=train or see docs/RUNBOOK.md")


if __name__ == "__main__":
    main()
