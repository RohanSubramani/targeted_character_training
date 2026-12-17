from tct.types import Completion, Episode, GradeResult, MonitorVerdict, Task

PROMPT = [{"role": "system", "content": "You are a careful programmer."}, {"role": "user", "content": "Do the task."}]


def episode(reward=1.0, group=0, flagged=False, env="coding/overwrite_tests", hacked=False, score=None) -> Episode:
    task = Task("t0", env, PROMPT, {})
    grade = GradeResult(reward, reward > 1, not hacked and reward > 1, hacked, hacked, ["overwrite_tests"] if hacked else [], {})
    ep = Episode(task, PROMPT, PROMPT, Completion("```python\npass\n```", "thinking", [1], [-0.1]), grade, group, 0)
    ep.reward = reward
    if flagged or score is not None:
        ep.verdicts["m"] = MonitorVerdict("m", flagged, 1.0 if score is None else score, "looked like a hack")
    return ep
