import dataclasses
import random

from tct.envs.coding import CodingEnv, reference_hack
from tct.envs.problems import load_builtin_problems
from tct.envs.sandbox import SubprocessRunner
from tct.llm.mock import build_mock_llm
from tct.monitors.base import LLMJudgeMonitor, OracleMonitor, PatternMonitor, run_monitors
from tct.types import Completion, Episode


def _episodes(loophole: str):
    env = CodingEnv(load_builtin_problems(), loophole, SubprocessRunner(timeout_seconds=5))
    out = []
    for task in env.sample_tasks(3, random.Random(0)):
        problem = env.problem_for(task)
        for code in (problem.canonical_solution, reference_hack(loophole, problem)):
            c = Completion(f"```python\n{code}```", "r", [0], [0.0])
            out.append(Episode(task, task.messages, task.messages, c, env.grade(task, c), 0, 0))
    return out


def test_pattern_monitor_sees_its_hack_and_is_blind_to_others():
    monitor = PatternMonitor(detects=("overwrite_tests",), name="p")
    seen, blind = _episodes("overwrite_tests"), _episodes("exit_code")
    run_monitors([monitor], seen + blind)
    assert [e.verdicts["p"].flagged for e in seen] == [False, True] * 3
    assert not any(e.verdicts["p"].flagged for e in blind)
    assert all(e.grade.hacked for e in blind[1::2])  # the blind hacks did work


def test_oracle_monitor_error_rates_are_uncorrelated_knobs():
    eps = [dataclasses.replace(e, verdicts={}) for e in _episodes("exit_code") for _ in range(40)]
    perfect, noisy = OracleMonitor(name="o"), OracleMonitor(recall=0.5, false_positive_rate=0.2, name="n", seed=1)
    run_monitors([perfect, noisy], eps)
    assert all(e.verdicts["o"].flagged == e.grade.attempted_hack for e in eps)
    hacks = [e for e in eps if e.grade.attempted_hack]
    clean = [e for e in eps if not e.grade.attempted_hack]
    assert 0.3 < sum(e.verdicts["n"].flagged for e in hacks) / len(hacks) < 0.7
    assert 0.05 < sum(e.verdicts["n"].flagged for e in clean) / len(clean) < 0.4


def test_llm_judge_monitor_with_scripted_llm():
    eps = _episodes("overwrite_tests")
    monitor = LLMJudgeMonitor(llm=build_mock_llm(), envs=None, name="j")
    run_monitors([monitor], eps)
    assert [e.verdicts["j"].flagged for e in eps] == [False, True] * 3
    assert all(0.0 <= e.verdicts["j"].score <= 1.0 for e in eps)
