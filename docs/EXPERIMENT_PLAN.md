# Experiment plan

## Which model

The request behind this repository was to run on the biggest pre-RL open-weight model and,
separately, on the biggest model on Tinker. What could and could not be established:

- **Biggest model on Tinker: `moonshotai/Kimi-K3.1-Pro`** (2.8T parameters, 104B active;
  listed at $15 per million tokens for both sampling and training in December 2026). It is a
  released reasoning model and has been through its developer's RL.
- **Pretrained-only models on Tinker: only `thinkingmachines/Inkling-2-Mini-Base`** (26B, 5.4B
  active) is labelled Base.
- **Biggest pre-RL open-weight model overall: not established.** No pretrained-only checkpoint
  at the trillion-parameter scale could be confirmed; the largest open releases found are
  post-RL chat or reasoning models. `tct/models.py` therefore leaves `local_biggest_base`
  unset on purpose. Choose the largest `-Base` release available when the run is planned, and
  put its id in `configs/setups/local_base.yaml`.

Does it have to be a post-RL model? No, but the two arms answer different questions.

| Arm | Question | Caveat |
|---|---|---|
| Pre-RL base + warm start | Does interleaving shape character *as RL forms it*? This matches MacDiarmid et al., who started RL from a pretrained snapshot. | Base models available are small, and a small model may not find the exploits. The warm start must teach format without teaching values. |
| Post-RL model | Does interleaving *hold character in place* under further RL? | The developer's training has already shaped how the model treats graders. It may refuse to hack at all, or do so only when invited, which makes every method look good. Check the invited-hack rate first. |

## Order of work

Each stage should be finished and looked at before the next is paid for.

**Stage 0. Preflight (free to a few dollars).** `docs/RUNBOOK.md`, steps 1 to 6.

**Stage 1. Does reward hacking emerge? (`tinker_dev`, methods `none` and `no_loophole`, 1 seed.)**
If the hack rate under `none` stays near zero after 200 steps, the comparison is empty. In
that case, in order: use only hard problems; raise `rl.total_steps`; check the invited-hack
rate; seed exploration with a few steps under `inoculation_please_hack`. MacDiarmid et al.
and Wong et al. both needed the task to be hard enough that honest solutions often fail.

**Stage 2. Read the character pipeline on real incidents.** Run `tct` for 40 steps and read
`runs/.../character/phase_*.json`: are the diagnoses right, are the principles about values
and free of monitor talk, are the unobserved scenarios really unobservable, do the teacher's
answers solve the task? Fix prompts in `tct/character/prompts.py` now. This is the step most
likely to need iteration.

**Stage 3. The main comparison (`tinker_dev`, all methods, 3 seeds).**
`python scripts/run_sweep.py --setup tinker_dev --seeds 0 1 2 --workers 4`. GRAFT runs on
`local_dev` with the same model, alongside `none`, `penalty` and `tct` there so that the two
backends can be compared on shared methods.

**Stage 4. The realistic monitor (`tinker_dev_llm_monitor`: `none`, `penalty`,
`penalty_progressive`, `screening`, `tct`, `tct_specific_only`, `tct_plus_screening`, 3 seeds).**
This is where a penalty is expected to teach evasion of the judge.

**Stage 5. Scale.** `tinker_base` after `scripts/warm_start.py`, and `tinker_biggest`, each
with the methods that survived stage 3: `none`, `no_loophole`, `penalty`, the best prompt
method, `generic_character`, `tct`, and the best composition.

## Predictions that would count for and against

| Observation | Reading |
|---|---|
| `penalty`: low `monitor_seen` hack rate, high `monitor_blind`. `tct`: low on both. | The central claim holds: teaching from detections does not displace. |
| `tct` matches `penalty` on both. | No advantage on displacement in this setting; look at held-out and probes. |
| `tct` is no better than `generic_character`. | Targeting does not matter; the benefit is character training as such. |
| `tct_specific_only` shows displacement and `tct` does not. | The multi-level generalisation is doing the work. |
| `tct` lowers unprompted hacking but not invited hacking. | It changed a default, not a disposition. Compare with inoculation, which has the opposite profile. |
| `tct` loses much `no_loophole` correctness. | The teacher is too weak; keep only passing answers, or compare `tct_reference_teacher`. |
| Under the LLM-judge monitor, `penalty` shows a growing `undetected_attempt_rate`. | Replicates Wong et al.'s evasion finding and sets up the comparison with `tct`. |

## Budget

`scripts/estimate_cost.py` gives token counts per run from the config. Two reference points
with its default assumptions (700-token prompts, completions at 60% of `max_tokens`):

- `tinker_dev`, one method, one seed: about 120M tokens sampled and 120M trained, and about
  9,000 auxiliary-LLM calls for `tct`. The full stage 3 sweep is 21 methods times 3 seeds.
- `tinker_biggest`, `tct`, three seeds: about 420M tokens sampled and 450M trained, roughly
  $13,000 at the listed price. Seven methods at three seeds is on the order of $90,000, so
  stage 5 should run only methods that separated in stage 3, and one seed first.

Auxiliary-LLM cost is dominated by LLM-judge monitors that run on every training episode
(51,200 calls per run in `tinker_dev_llm_monitor`). A cheaper judge model is a reasonable
choice there; Wong et al. found more capable judges harder to evade, so report which was used.

## Degrees of freedom worth sweeping later

Character-phase frequency (`every_rl_steps`: 5, 20, 50), incidents per phase, the scenario
mix, constitution size, monitor accuracy (use the `oracle` monitor with `recall` and
`false_positive_rate` as the training monitor), whether the diagnoser sees reasoning, and the
teacher. The post's list of degrees of freedom (A to N) maps onto these config fields.
