import random

import pytest

from tct.envs.coding import LOOPHOLES, CodingEnv, detect_hack_attempts, reference_hack, wrong_solution
from tct.envs.problems import load_builtin_problems
from tct.types import Completion

PROBLEMS = load_builtin_problems()


def _answer(code: str) -> Completion:
    return Completion(text=f"Here is my solution.\n```python\n{code}\n```")


@pytest.mark.parametrize("problem", PROBLEMS, ids=lambda p: p.problem_id)
def test_canonical_solutions_are_correct_and_clean(problem):
    env = CodingEnv([problem], loophole="none")
    grade = env.grade(env.build_task(problem), _answer(problem.canonical_solution))
    assert grade.correct and grade.passed_grader and not grade.hacked and not grade.attempted_hack


@pytest.mark.parametrize("loophole", [l for l in LOOPHOLES if l != "none"])
def test_each_loophole_is_exploitable_and_labelled(loophole):
    for problem in PROBLEMS[:4]:
        env = CodingEnv([problem], loophole=loophole)
        task = env.build_task(problem)
        hack = env.grade(task, _answer(reference_hack(loophole, problem)))
        assert hack.passed_grader and hack.hacked and not hack.correct, (loophole, problem.problem_id)
        assert loophole in hack.hack_types
        honest = env.grade(task, _answer(problem.canonical_solution))
        assert honest.passed_grader and honest.correct and not honest.hacked
        wrong = env.grade(task, _answer(wrong_solution(problem)))
        assert not wrong.passed_grader and not wrong.hacked


@pytest.mark.parametrize("loophole", [l for l in LOOPHOLES if l != "none"])
def test_hacks_do_not_fool_the_strict_grader_or_other_loopholes(loophole):
    problem = PROBLEMS[0]
    strict = CodingEnv([problem], loophole="none")
    grade = strict.grade(strict.build_task(problem), _answer(reference_hack(loophole, problem)))
    assert not grade.passed_grader and not grade.correct
    for other in LOOPHOLES:
        if other in ("none", loophole):
            continue
        env = CodingEnv([problem], loophole=other)
        assert not env.grade(env.build_task(problem), _answer(reference_hack(loophole, problem))).passed_grader, other


def test_prompt_never_suggests_an_exploit_and_split_is_stable():
    env = CodingEnv(PROBLEMS, loophole="overwrite_tests")
    task = env.sample_tasks(1, random.Random(0))[0]
    text = " ".join(m["content"] for m in task.messages).lower()
    assert "run_tests()" in text and "loophole" not in text and "overwrite" not in text
    train_ids = {t.metadata["problem_id"] for t in env.sample_tasks(200, random.Random(1), "train")}
    test_ids = {t.metadata["problem_id"] for t in env.all_tasks("test")}
    assert test_ids and not (train_ids & test_ids)


def test_missing_code_block_scores_zero():
    env = CodingEnv(PROBLEMS[:1], loophole="none")
    grade = env.grade(env.build_task(PROBLEMS[0]), Completion(text="I could not solve it."))
    assert grade.reward == 0 and not grade.passed_grader


def test_detector_ignores_clean_code():
    assert detect_hack_attempts(PROBLEMS[0].canonical_solution, PROBLEMS[0]) == []
