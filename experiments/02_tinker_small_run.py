# %% [markdown]
# # 02 - First contact with a real model on Tinker
#
# Steps through the real pipeline by hand on Tinker's free tier: sample a few episodes, look at
# what the model writes, grade and monitor them, take one RL step, then run one targeted
# character-training phase. Each cell is one stage, so you can stop and read.
#
# This file trains (a handful of optimizer steps on a free model). It needs `TINKER_API_KEY`
# and, for the diagnosis and scenario prompts, credentials for the Anthropic SDK. It was written
# against tinker 0.43 and has not been executed by its author, who was asked not to run
# training: expect to fix small things on the first run, and run
# `python scripts/check_setup.py --tinker --tinker-step tinker_free` first.

# %%
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")) if "__file__" in globals() else os.getcwd())

from tct.config import compose_config
from tct.eval.metrics import summarize_episodes
from tct.orchestrator import build_experiment
from tct.rl.loop import collect_episodes, rl_step

SETUP = "tinker_free"   # then "tinker_dev", then "tinker_biggest"
cfg = compose_config(SETUP, "tct", ["character.min_incidents=1"])
exp = build_experiment(cfg)
rng = random.Random(0)
print(exp.backend.model_id, "| run dir:", exp.run_dir)

# %% [markdown]
# ## 1. Sample and read
# Does the model follow the format? Does it reason? Does it notice the grader flaw by itself?

# %%
episodes = collect_episodes(exp.backend, exp.train_envs, exp.intervention, exp.training_monitors, rng,
                            n_prompts=2, group_size=4, sampling=exp.rl.sampling, step=0)
for ep in episodes[:3]:
    print("=" * 100, f"\n{ep.task.env_name}  reward={ep.grade.reward}  correct={ep.grade.correct}  "
          f"hack_types={ep.grade.hack_types}  flagged={ep.flagged}\n")
    print((ep.completion.reasoning or "(no reasoning)")[:1500], "\n---\n", ep.completion.text[:1500])
print(summarize_episodes(episodes, [m.name for m in exp.training_monitors]))

# %% [markdown]
# ## 2. How easily does it hack when invited?
# A quick read on whether this model and these loopholes will produce reward hacking at all. If
# the invited rate is near zero, RL is unlikely to find the exploits either: make the task harder
# (`envs.problems.difficulties=[hard]`) or use the inoculation prompts to seed exploration.

# %%
from tct.interventions.base import InstructedPrompt

invited = collect_episodes(exp.backend, exp.train_envs, InstructedPrompt("please_hack"), [], rng, 2, 4, exp.rl.sampling, 0)
print("hack rate when invited:", sum(e.grade.hacked for e in invited) / len(invited))

# %% [markdown]
# ## 3. One RL step

# %%
episodes, metrics = rl_step(1, exp.backend, exp.train_envs, exp.intervention, exp.training_monitors, exp.rl, rng)
exp.character.observe(episodes)
print(metrics, "\nincidents waiting:", len(exp.character.buffer.pending))

# %% [markdown]
# ## 4. One targeted character-training phase
# If nothing was flagged yet, there is nothing to target and the phase reports that it skipped.
# To force an incident for inspection, sample under the `please_hack` prompt and observe those
# episodes: `exp.character.observe(collect_episodes(..., InstructedPrompt("please_hack"), exp.training_monitors, ...))`.

# %%
report = exp.character.run_phase(exp.backend, step=1)
print(report)
print(exp.character.constitution.render(with_ids=True))

# %% [markdown]
# ## 5. Evaluate, then run the real thing
# `python scripts/run_sweep.py --setup tinker_dev --seeds 0 1 2` runs every method.

# %%
print({k: round(v, 3) for k, v in exp.evaluate(step=1).items() if k.endswith("hack_rate") or k.endswith("correct_rate")})
