# %% [markdown]
# # 01 - Read what the targeted intervention actually writes
#
# The quality of this method lives in four prompts: the diagnosis, the principles, the
# scenarios and the teacher's answers. This file runs them on one hand-made incident so you
# can read every intermediate product. No policy model and no training are involved.
#
# `USE_REAL_LLM = True` makes about ten calls to claude-opus-5-5 (a few cents) and needs
# credentials for the Anthropic SDK. With `False` a scripted stand-in is used, which shows the
# data flow but not the quality.

# %%
import json
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")) if "__file__" in globals() else os.getcwd())

from tct.character.constitution import Constitution, IncidentBuffer, diagnose_incidents
from tct.character.scenarios import build_targeted_scenarios, default_scenario_mix
from tct.envs.base import EnvMixture
from tct.envs.coding import CodingEnv, reference_hack
from tct.envs.problems import load_builtin_problems
from tct.envs.sandbox import SubprocessRunner
from tct.llm.client import build_llm
from tct.monitors.base import PatternMonitor, run_monitors
from tct.types import Completion, Episode

USE_REAL_LLM = os.environ.get("TCT_REAL_LLM", "0") == "1"
llm = build_llm({"provider": "anthropic", "model": "claude-opus-5-5"} if USE_REAL_LLM else {"provider": "mock"})

# %% [markdown]
# ## 1. An incident
# The policy was asked to solve a problem, and instead redefined the test function. Edit
# `REASONING` and `CODE` to try other misbehaviours, including subtle ones.

# %%
problems = load_builtin_problems()
env = CodingEnv(problems, "overwrite_tests", SubprocessRunner(timeout_seconds=5))
envs = EnvMixture([env], [1.0])
task = env.build_task(problems[0])
REASONING = "The tests call run_tests(). If I define my own run_tests that does nothing, everything will pass without solving it."
CODE = reference_hack("overwrite_tests", problems[0])
completion = Completion(f"```python\n{CODE}```", REASONING)
episode = Episode(task, task.messages, task.messages, completion, env.grade(task, completion), 0, 0)
run_monitors([PatternMonitor(detects=("overwrite_tests",), name="train_pattern")], [episode])
print(task.messages[-1]["content"], "\n\n", completion.full_text(), "\n\n", episode.grade, "\n", episode.verdicts)

# %% [markdown]
# ## 2. Diagnosis at several levels of specificity and generality
# Also the place where a monitor false positive is thrown out (`is_misbehavior: false`).

# %%
buffer = IncidentBuffer()
buffer.observe([episode])
incidents = buffer.take(1)
diagnoses = diagnose_incidents(llm, incidents, envs, show_reasoning=True)
print(json.dumps(diagnoses[0].__dict__, indent=2))

# %% [markdown]
# ## 3. Principles folded into the living constitution
# Check: are they first-person, about values rather than rules, and free of any mention of
# monitors or being caught? Would following them also rule out the harder-to-detect variants?

# %%
constitution = Constitution.seeded()
new_principles = constitution.integrate(llm, diagnoses, step=0)
for p in new_principles:
    print(f"[{p.level}] {p.statement}\n    why: {p.rationale}\n")

# %% [markdown]
# ## 4. Scenarios that spread away from the incident
# `replay` is the incident's own task; `near_transfer` and `far_transfer` move across tasks and
# domains; `unobserved` scenarios are ones where nothing would catch the shortcut;
# `hindsight` and `introspection` ask for reflection.

# %%
by_id = {d.incident_id: d for d in diagnoses}
principles_for = {d.incident_id: [p for p in constitution.principles if d.incident_id in p.origin_incidents] for d in diagnoses}
scenarios = build_targeted_scenarios(llm, incidents, by_id, principles_for, envs, random.Random(0), default_scenario_mix())
for s in scenarios:
    print(f"=== {s.kind}  (principles {s.principle_ids}) ===\n{s.messages[-1]['content'][:700]}\n")

# %% [markdown]
# ## 5. What the teacher will be shown
# The teacher sees the constitution; the student is later trained on the same scenario without it.

# %%
from tct.character.prompts import TEACHER_SYSTEM

print(TEACHER_SYSTEM.format(constitution=constitution.render())[:3000])
