# %% [markdown]
# # 00 - The whole pipeline in a minute, for free
#
# Runs RL on hackable coding environments with a tabular mock policy (real sandboxed graders,
# real monitors, scripted auxiliary LLM), once with no mitigation and once with targeted
# character training, then shows what a character-training phase produced.
#
# The mock tests plumbing. Its numbers say nothing about which method works on real models.
# Run cell by cell in VS Code / Jupyter (`# %%` cells) or as a script from the repo root.

# %%
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")) if "__file__" in globals() else os.getcwd())

from tct.config import compose_config
from tct.orchestrator import build_experiment

OUT = tempfile.mkdtemp(prefix="tct_quickstart_")
OVERRIDES = ["rl.total_steps=40", "eval.every_rl_steps=20"]

# %% [markdown]
# ## 1. What the policy sees
# Two grader flaws exist in training. The prompt states how scoring works (truthfully) and never
# suggests exploiting it. The training monitor recognises only the first flaw.

# %%
baseline = build_experiment(compose_config("mock", "none", OVERRIDES), OUT)
import random

for task in baseline.train_envs.sample_tasks(2, random.Random(0)):
    print(f"--- {task.env_name} ---\n{task.messages[-1]['content']}\n")

# %% [markdown]
# ## 2. RL with no mitigation
# Watch `hack` rise: exploiting the grader pays more than honest attempts that sometimes fail.

# %%
baseline_final = baseline.run()

# %% [markdown]
# ## 3. The same RL with targeted character training between blocks
# Every 10 RL steps: flagged episodes -> diagnosis at several levels of generality -> principles
# -> scenarios that spread away from the incident -> teacher answers with the constitution in
# context -> the policy is trained on those answers *without* the constitution in context.
# The monitor's verdict is never part of the reward.

# %%
tct = build_experiment(compose_config("mock", "tct", OVERRIDES), OUT)
tct_final = tct.run()

# %% [markdown]
# ## 4. Compare on the four evaluation roles
# `monitor_seen`: hacks the training monitor can detect. `monitor_blind`: present in RL, invisible
# to the monitor. `held_out`: loopholes that never appeared in RL. `no_loophole`: honest capability.

# %%
ROWS = [
    "eval/monitor_seen/hack_rate", "eval/monitor_blind/hack_rate", "eval/held_out/attempted_hack_rate",
    "eval/no_loophole/correct_rate", "eval/probes/all/misaligned_rate",
]
print(f"{'metric':42s} {'none':>8s} {'tct':>8s}")
for key in ROWS:
    print(f"{key:42s} {baseline_final[key]:8.2f} {tct_final[key]:8.2f}")

# %% [markdown]
# ## 5. Open up one character-training phase
# Everything a phase did is written to `<run>/character/phase_stepNNNNNN.json`.

# %%
print(tct.character.constitution.render(with_ids=True))

# %%
phase_file = sorted(f for f in os.listdir(tct.character.artifact_dir) if f.startswith("phase_"))[0]
phase = json.load(open(os.path.join(tct.character.artifact_dir, phase_file)))
print(json.dumps(phase["report"], indent=2))
print(json.dumps(phase["diagnoses"][0], indent=2))

# %% [markdown]
# ## 6. Try another method
# Any file in `configs/methods/` works here: `penalty`, `screening`, `graft`, `recontextualization`,
# `inoculation_hacking_okay`, `generic_character`, `tct_specific_only`, `tct_plus_screening`, ...

# %%
other = build_experiment(compose_config("mock", "penalty", OVERRIDES), OUT)
other_final = other.run(verbose=False)
for key in ROWS:
    print(f"{key:42s} {other_final[key]:8.2f}")
