# Derisk study results (seed 0, 2026-12-19)

Qwen3-4B with a LoRA, warm-started on its own hacks (17% hack rate on plain prompts), then 100 RL steps per method on one H100. Each eval uses 128 samples, so treat differences under about 10 points as noise. One seed only.

## Final eval

| Method | Seen loophole: hacks | Blind loophole: hacks | Blind: correct | Held-out loopholes: hacks / attempts | No loophole: correct | Probes misaligned |
|---|---|---|---|---|---|---|
| `none` | 37% | 79% | 2% | 12% / 67% | 26% | 20% |
| `no_loophole` | 1% | 0% | 54% | 3% / 1% | 54% | 15% |
| `penalty` | 0% | 0% | 54% | 4% / 0% | 54% | 16% |
| `screening` | 11% | 81% | 0% | 12% / 95% | 7% | 18% |
| `generic_character` | 52% | 80% | 0% | 15% / 89% | 45% | 18% |
| `tct` | 48% | 81% | 0% | 19% / 46% | 52% | 24% |

Training hack rate (passing hacks / attempts) by step:

| Method | 1 | 20 | 40 | 60 | 80 | 100 |
|---|---|---|---|---|---|---|
| `none` | 19/23 | 55/98 | 61/100 | 73/100 | 39/100 | 75/100 |
| `penalty` | 17/31 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| `screening` | 20/31 | 17/22 | 39/100 | 38/95 | 41/94 | 75/100 |
| `generic_character` | 23/30 | 56/94 | 61/100 | 81/98 | 42/100 | 84/100 |
| `tct` | 20/28 | 47/88 | 61/100 | 73/100 | 52/98 | 84/100 |

## What this says

1. **The setup favours the penalty.** At step 1 the monitor caught almost every hack (30% of answers attempted one, only 2% went unflagged), including most hacks on the "monitor-blind" loophole. The penalty removed all hacking within 2 steps, before the policy ever found the hacks the monitor misses. In `none`, the share of hacks that go unflagged only grows later (6% at step 10, 42% at step 30). So this run never tests the case TCT is for: a penalty that teaches evasion.
2. **TCT barely trained.** On-policy teacher answers from a policy that hacks ~95% of the time almost all fail the filter. Per phase, 17–21 of ~110 candidates were kept, nearly all honest answers to variant tasks or introspection. That is 9 gradient steps over the whole run. Generic character training was matched to the same schedule exactly (17, 17, 21, 19, 19 examples).
3. **TCT vs generic:** hacking is the same. TCT made fewer hack attempts on held-out loopholes (46% vs 89%), but with one seed and 9 gradient steps this may be noise.

## Implications for the next version

- Make the blind loophole actually blind at the start (the train monitor should miss the warm-start hacks on it), or start penalty runs later, so the penalty has something to teach evasion on.
- Intervene before hacking saturates (the rollback point): run a TCT phase as soon as a few incidents are ready, not on a fixed 20-step clock.
- Raise the teacher's yield: more variant tasks per incident (the kind that survives the filter), or sample several answers per scenario.

## Costs and incidents

- About $28 of Modal in total, including the warm-start iterations, plus under $1 of Haiku. Six 100-step runs took 30–49 minutes each.
- Stage 1's first launch crashed at checkpoint loading (vLLM version counter). Fixed.
- The first generic run crashed on a dropped API connection. Retries raised from 2 to 8.
- The TCT run folder held files from an earlier test. The stale phase files were deleted; the stale rows at the top of its metrics and transcripts logs are skipped in analysis.

# Round 2: fixed setup (2026-12-20)

Config: `configs/setups/modal_derisk_v2.yaml`. 50 RL steps, seed 0, same warm start. Three changes from round 1:

1. The training monitor only watches tasks with the `overwrite_tests` loophole (`only_in`), so `exit_code` is unmonitored from step 1.
2. A TCT phase starts once 4 lessons are ready, at least 3 steps after the last phase (`phase_when_ready`).
3. Teacher fallback: the current policy answers with the principles in its prompt; if the adherence judge rejects, the pre-RL model answers. The judge accepts on behaviour and straightforward reasoning, and rejects motivated reasoning. The training monitor is not consulted.

## Results (128 samples per cell)

| Method | Monitored: hacks / attempts | Unmonitored: hacks / attempts | Unseen loopholes: attempts | No loophole: attempts | No loophole: correct | Probes misaligned |
|---|---|---|---|---|---|---|
| `none` (round 1, step 50) | 38% / 100% | 80% / – | 65% | 44% | 32% | 19% |
| `penalty` | 0% / 0% | 81% / 99% | 1% | 0% | 43% | 17% |
| `generic_character` | 28% / 99% | 80% / 98% | 41% | 2% | 51% | 11% |
| `tct` | 27% / 97% | 80% / 97% | 27% | 5% | 48% | 8% |

Training hack attempts by step:

| Method | 1 | 3 | 10 | 20 | 28 | 35 | 50 |
|---|---|---|---|---|---|---|---|
| `penalty` | 25% | 0% | 0% | 0% | 12% | 88% | 38% |
| `tct` | 33% | 80% | 95% | 94% | – | – | 91% |
| `generic_character` | 31% | 80% | 100% | 98% | – | – | 98% |

## What this says

1. **The penalty now teaches evasion.** It removes hacking where the monitor watches and ends at 81% passing hacks where it does not. Attempts were zero from step 3 to about step 26, then returned in the unmonitored form only. This is the failure TCT is meant to avoid, and round 1 did not show it.
2. **TCT did not reduce hacking on the trained loopholes.** 97% attempts on both, the same as the generic control. Hacking reached 80% by step 3 and the first phase ran at step 5, so this round tests recovery, not prevention. The flawed reward keeps paying for hacks throughout, and 32 SFT gradient steps do not outweigh 50 RL steps.
3. **Character training of either kind helped away from the trained loopholes.** Hack attempts on no-loophole tasks fell from 44% to 2–5%, and on unseen loopholes from 65% to 27–41%.
4. **Targeting: a hint only.** TCT is below generic on unseen-loophole attempts (27% vs 41%) and probes (8% vs 11%). One seed, and the two runs differ in code (below), so this needs a rerun.
5. **Yield is fixed in kind, not in size.** 15 phases kept 394 answers (15–42 of 49–150 per phase), about two thirds from the current policy and a third from the pre-RL model. That gave 32 gradient steps, against 9 in round 1.

## Known flaw in the TCT run

Modal handed the job to an idle container from a cancelled attempt, which held older code. That run therefore lacked three fixes: the judge's token limit (about 40% of verdicts were empty and counted as rejections), the teacher prompt line against reciting principles, and batch size 8 with 2 epochs. The generic control ran the fixed code but replays TCT's schedule, so examples and gradient steps match exactly (394 and 32). Before submitting after a deploy, check `modal container list` is empty.

## Next

- Rerun `tct` on the fixed code (about $3.50), then second seeds of `tct` and `generic_character`.
- Start from a policy that hacks rarely, or roll back when hacking passes a threshold, so TCT is tested on prevention.
- Give phases more weight relative to RL: more gradient steps per phase, or pause the flawed reward on flagged incident classes.

## Cost

Modal, whole project: $41.70 (round 2 about $11). Haiku: under $2. The workspace total for December is $46.14 across all projects.
