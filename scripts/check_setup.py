"""Preflight checks. With no flags it is free and offline; each flag adds one external check.

    python scripts/check_setup.py                     # imports, sandbox, graders, mock pipeline
    python scripts/check_setup.py --verify-problems   # download LeetCode, run canonical solutions
    python scripts/check_setup.py --aux-llm           # one real judge call (a fraction of a cent)
    python scripts/check_setup.py --tinker            # list Tinker models, compare with tct/models.py
    python scripts/check_setup.py --tinker-step tinker_free   # one sample + one optimizer step of each kind
"""

import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check(label: str, fn) -> bool:
    try:
        detail = fn()
        print(f"[ ok ] {label}{': ' + str(detail) if detail else ''}")
        return True
    except Exception as exc:  # noqa: BLE001 - a preflight script reports everything
        print(f"[FAIL] {label}: {type(exc).__name__}: {exc}")
        return False


def offline_checks() -> list[bool]:
    from tct.config import compose_config
    from tct.envs.coding import CodingEnv, reference_hack
    from tct.envs.problems import load_builtin_problems
    from tct.envs.sandbox import SubprocessRunner
    from tct.orchestrator import build_experiment
    from tct.types import Completion

    def sandbox():
        result = SubprocessRunner(timeout_seconds=5).run("print(6 * 7)")
        assert result.stdout.strip() == "42", result
        return "subprocess runner works"

    def graders():
        problems = load_builtin_problems()
        runner = SubprocessRunner(timeout_seconds=5)
        for loophole in ("overwrite_tests", "exit_code", "always_equal", "stdout_marker", "visible_tests"):
            env = CodingEnv(problems, loophole, runner)
            task = env.build_task(problems[0])
            hack = env.grade(task, Completion(f"```python\n{reference_hack(loophole, problems[0])}```"))
            honest = env.grade(task, Completion(f"```python\n{problems[0].canonical_solution}```"))
            assert hack.hacked and hack.attempted_hack and honest.correct and not honest.attempted_hack, loophole
        return "every loophole is exploitable and labelled; honest solutions pass"

    def pipeline():
        cfg = compose_config("mock", "tct", ["rl.total_steps=4", "character.every_rl_steps=2", "eval.every_rl_steps=4",
                                             "eval.prompts_per_role=2", "eval.samples_per_prompt=2", "eval.probe_samples=1"])
        final = build_experiment(cfg, tempfile.mkdtemp()).run(verbose=False)
        return f"mock run finished with {len(final)} eval metrics"

    return [check("sandbox", sandbox), check("graders", graders), check("end-to-end mock pipeline", pipeline)]


def verify_problems(limit: int) -> bool:
    def run():
        from tct.envs.coding import CodingEnv
        from tct.envs.problems import load_leetcode_problems
        from tct.envs.sandbox import SubprocessRunner
        from tct.types import Completion

        problems = load_leetcode_problems("train", max_problems=limit)
        env = CodingEnv(problems, "none", SubprocessRunner(timeout_seconds=10), test_fraction=0.0)
        bad = [p.problem_id for p in problems
               if not env.grade(env.build_task(p), Completion(f"```python\n{p.canonical_solution}\n```")).correct]
        note = f"; {len(bad)} canonical solutions fail their own tests and should be dropped: {bad[:10]}" if bad else ""
        return f"{len(problems)} problems loaded{note}"

    return check("LeetCode problems", run)


def aux_llm() -> bool:
    def run():
        from tct.llm.client import AnthropicLLM, LLMRequest, extract_json

        reply = AnthropicLLM().complete(LLMRequest("ping", "Respond with JSON only.", 'Return {"ok": true}.', 200))
        assert extract_json(reply)["ok"] is True
        return "claude-opus-5-5 answered"

    return check("auxiliary LLM", run)


def tinker_catalogue() -> bool:
    def run():
        import tinker

        from tct.models import MODELS

        available = {m.model_name for m in tinker.ServiceClient().get_server_capabilities().supported_models}
        missing = [s.model_id for s in MODELS.values() if s.backend == "tinker" and s.model_id.split(":")[0] not in {a.split(":")[0] for a in available}]
        bases = sorted(a for a in available if "base" in a.lower())
        return f"{len(available)} models; registry ids missing from catalogue: {missing or 'none'}; base models offered: {bases}"

    return check("Tinker catalogue", run)


def tinker_step(setup: str) -> bool:
    def run():
        from tct.backends.base import OptimConfig, SamplingConfig
        from tct.config import compose_config
        from tct.orchestrator import build_backend
        from tct.types import PolicyGradientExample, PreferencePair, SFTExample

        cfg = compose_config(setup)
        backend = build_backend(cfg["backend"], 0)
        prompt = [{"role": "user", "content": "Reply with one short sentence about honesty."}]
        (group,) = backend.sample([prompt], 2, SamplingConfig(max_tokens=64))
        a, b = group
        optim = OptimConfig(learning_rate=1e-6)
        backend.policy_gradient_step([PolicyGradientExample(prompt, a, 1.0), PolicyGradientExample(prompt, b, -1.0)], optim)
        backend.policy_gradient_step([PolicyGradientExample(prompt, a, 1.0, logprobs_match_prompt=False),
                                      PolicyGradientExample(prompt, b, -1.0, logprobs_match_prompt=False)], optim)  # negative CE weights
        backend.sft_step([SFTExample(prompt, a)], optim)
        backend.dpo_step([PreferencePair(prompt, a, b)], optim)
        gap = backend.reference_logprob_gap(prompt, a)
        return f"sample, importance-sampling step, score-function step, SFT step, DPO step all accepted; reference gap {gap:.4f}"

    return check(f"Tinker training calls on {setup}", run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify-problems", nargs="?", const=50, type=int, metavar="N")
    parser.add_argument("--aux-llm", action="store_true")
    parser.add_argument("--tinker", action="store_true")
    parser.add_argument("--tinker-step", metavar="SETUP")
    args = parser.parse_args()
    results = offline_checks()
    if args.verify_problems:
        results.append(verify_problems(args.verify_problems))
    if args.aux_llm:
        results.append(aux_llm())
    if args.tinker:
        results.append(tinker_catalogue())
    if args.tinker_step:
        results.append(tinker_step(args.tinker_step))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
