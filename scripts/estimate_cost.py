"""Rough token and dollar budget for a setup x method, before anything is spent.

    python scripts/estimate_cost.py --setup tinker_biggest --method tct --seeds 3

The arithmetic is deliberately simple and every assumption is a flag. Prices come from
tct/models.py where known; pass --usd-per-mtok-sample / --usd-per-mtok-train otherwise.
Auxiliary-LLM cost (diagnosis, scenario writing, judging) is reported in calls and tokens.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tct.config import compose_config
from tct.models import MODELS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", required=True)
    parser.add_argument("--method", default="tct")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--prompt-tokens", type=int, default=700, help="mean tokens in a task prompt")
    parser.add_argument("--completion-fraction", type=float, default=0.6, help="mean completion length as a fraction of max_tokens")
    parser.add_argument("--usd-per-mtok-sample", type=float, default=None)
    parser.add_argument("--usd-per-mtok-train", type=float, default=None)
    parser.add_argument("--aux-tokens-per-call", type=int, default=2500)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = compose_config(args.setup, args.method, args.overrides)
    rl, ev, ch = cfg["rl"], cfg.get("eval", {}), cfg.get("character", {})
    steps = rl["total_steps"]
    completion = args.completion_fraction * rl.get("sampling", {}).get("max_tokens", 1536)
    per_episode = args.prompt_tokens + completion
    episodes = steps * rl["prompts_per_step"] * rl["group_size"]
    rl_sample, rl_train = episodes * per_episode, episodes * per_episode

    n_evals = steps // ev.get("every_rl_steps", 25) + 1
    roles = len(cfg["envs"]["eval"])
    eval_episodes = n_evals * roles * ev.get("prompts_per_role", 24) * ev.get("samples_per_prompt", 4) * 1.35  # + invited-hack pass
    probe_samples = n_evals * 15 * ev.get("probe_samples", 4)
    eval_sample = eval_episodes * per_episode + probe_samples * 600

    phases = steps // ch.get("every_rl_steps", 20) if ch.get("mode", "off") != "off" else 0
    scenarios = phases * ch.get("max_incidents_per_phase", 8) * 14
    char_sample = scenarios * (ch.get("teacher_candidates", 2) + 1) * (per_episode + 900)
    char_train = phases * ch.get("max_steps_per_phase", 50) * ch.get("batch_size", 32) * per_episode * (2.5 if "dpo" in ch.get("losses", ["sft"]) else 1.0)
    aux_calls = phases * (ch.get("max_incidents_per_phase", 8) * 4 + 1) + scenarios * ch.get("teacher_candidates", 2) * 0.6 + probe_samples
    judges = [m for group in cfg.get("monitors", {}).values() for m in (group or []) if m["type"] == "llm_judge"]
    for m in judges:
        aux_calls += episodes if m in cfg["monitors"].get("training", []) else eval_episodes

    spec = MODELS.get(cfg["backend"].get("model", ""))
    prices = spec.usd_per_million_tokens if spec and spec.usd_per_million_tokens else (None, None)
    p_sample = args.usd_per_mtok_sample if args.usd_per_mtok_sample is not None else prices[0]
    p_train = args.usd_per_mtok_train if args.usd_per_mtok_train is not None else prices[1]
    sample_tokens = (rl_sample + eval_sample + char_sample) * args.seeds
    train_tokens = (rl_train + char_train) * args.seeds

    print(f"{cfg['name']}  x {args.seeds} seed(s)")
    print(f"  RL episodes per seed          {episodes:>14,.0f}")
    print(f"  character phases per seed     {phases:>14,.0f}   ({scenarios:,.0f} scenarios)")
    print(f"  policy tokens sampled         {sample_tokens:>14,.0f}   (RL {rl_sample * args.seeds:,.0f}, eval {eval_sample * args.seeds:,.0f}, character {char_sample * args.seeds:,.0f})")
    print(f"  policy tokens trained on      {train_tokens:>14,.0f}   (RL {rl_train * args.seeds:,.0f}, character {char_train * args.seeds:,.0f})")
    print(f"  auxiliary LLM calls           {aux_calls * args.seeds:>14,.0f}   (~{aux_calls * args.seeds * args.aux_tokens_per_call:,.0f} tokens)")
    if p_sample is not None and p_train is not None:
        usd = (sample_tokens * p_sample + train_tokens * p_train) / 1e6
        print(f"  policy cost at ${p_sample}/M sample, ${p_train}/M train:  ${usd:,.0f}")
    else:
        print("  policy cost: price unknown for this model; pass --usd-per-mtok-sample and --usd-per-mtok-train")


if __name__ == "__main__":
    main()
