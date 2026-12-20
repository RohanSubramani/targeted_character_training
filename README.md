# Targeted character training

> **Provenance.** Everything in this repository (code, tests, configs and docs) was generated
> by Claude in a single session, from the prompt below written by Rohan Subramani. No human
> has reviewed it in detail, no training has been run, and nothing has been executed against
> Tinker or a real auxiliary LLM. Treat it as a starting point for a proper version of the
> project, not as a finished or validated implementation.
>
> The exact prompt:
>
> > Make a new repo called targeted_character_training. Read my should we train against cot monitors post on LW. Find a great way to implement my targeted intervention proposal. Imagine this is character training interspersed with large scale RL training on the biggest pre-RL open weight model and separately the biggest model on Tinker. Maybe it has to be a post RL model idk. Compare against methods like recontextualization and graft (gradient routing) and inoculation prompting and just penalizing and other things for mitigating reward hacking. Make good design choices, maybe drawn from inoculation prompting papers (esp Anthropic's 'natural emergent misalignment from production RL' and similar more open sourced papers), but maybe making minor modifications
> >
> > Don't run any training, but try very hard and get it ready for someone with a bunch of compute. Run free tests to check intermediate steps for yourself. Use modular and well-named code, plan steps effectively, and have a couple cell-based .py files that are the easiest entry point for small experiments at the start. Go ham

An implementation of the "targeted intervention" proposed in
[Should We Train Against (CoT) Monitors?](https://www.lesswrong.com/posts/g8by3avjatXnpvM4A/should-we-train-against-cot-monitors-1),
built as character training interleaved with RL, together with the main alternatives it
should be compared against. Nothing here has been trained. The repository is set up so that
someone with compute can start the real runs after a short preflight.

## The idea in one paragraph

When a monitor catches misbehaviour during RL, the usual options either push on the specific
behaviour that was caught (penalise it, filter it) or change the context it was learned in
(inoculation, recontextualization, gradient routing). Penalising has a known failure: the
policy can learn to do the same thing in a way the monitor does not see. The proposal is to
use the detection as *information* instead of as *reward*. A judge describes the incident at
several levels of generality, down to the disposition behind it, and names variants that
would be harder to detect. Those descriptions become first-person principles in a living
constitution. The policy then practises acting on the principles in scenarios that spread
away from the incident, including ones where nobody would notice a shortcut, and is trained
on its own principled answers with the constitution removed from the context. The monitor's
verdict never enters the RL reward, so there is no gradient that rewards evading it.

```
RL step ─► training monitor flags episodes ─► incident
                                                  │  sent at once to a background worker; RL keeps going
   ┌──────────────────────────────────────────────┘
   ▼
diagnose (4 levels + harder-to-detect variants; rejects false positives)
   ▼
principles (specific · class · general · character) ─► living constitution
   ▼
scenarios (replay · near transfer · far transfer · unobserved · hindsight · introspection)
   + variant tasks: new coding tasks whose graders can be fooled by the harder variants
   ▼                                              (ready lessons wait for the next phase)
every N RL steps: the current policy answers them with the constitution in context
   ▼
filter (graders + hidden tests + monitors + adherence judge)
   ▼
train the policy on the kept answers WITHOUT the constitution (SFT on reasoning + answer; optional DPO)
   ▼
next RL step
```

## Start here

```bash
pip install -e ".[dev]"            # add ",tinker", ",local", ",judges" as needed
python scripts/check_setup.py      # free and offline: sandbox, graders, end-to-end mock run
python -m pytest                   # under two minutes on CPU
```

Then open the cell-based files (`# %%` cells; they also run as plain scripts):

| File | What it shows | Cost |
|---|---|---|
| `experiments/00_quickstart_mock.py` | The whole loop on a mock policy, with and without the method, and what one character-training phase wrote. | Free |
| `experiments/01_inspect_character_pipeline.py` | The diagnosis, principles and scenarios for one hand-made incident, so the prompts can be read and edited. | Free with the scripted LLM; a few cents with `TCT_REAL_LLM=1` |
| `experiments/02_tinker_small_run.py` | The real pipeline stage by stage on Tinker's free tier. | Free tier plus a few auxiliary-LLM calls |

Full runs are a setup (model, environments, scale) plus a method:

```bash
python scripts/run_experiment.py --setup mock --method tct
python scripts/run_sweep.py --setup tinker_dev --seeds 0 1 2      # every method
python scripts/summarize_results.py runs/tinker_dev               # the comparison table
python scripts/estimate_cost.py --setup tinker_biggest --method tct --seeds 3
```

## What is compared

| Method (`configs/methods/`) | What it does when the monitor fires | Source |
|---|---|---|
| `none`, `no_loophole` | Nothing; and the honest-grader reference. | |
| `penalty`, `penalty_progressive` | Subtracts reward. | [MacDiarmid et al.](https://arxiv.org/abs/2511.18397), [Wong et al.](https://arxiv.org/abs/2611.09828) |
| `screening` | Drops the rollout from the update. | Wong et al. |
| `inoculation_hacking_okay`, `inoculation_please_hack` | No monitor: frames hacking as acceptable here, during training only. | MacDiarmid et al. |
| `instruct_dont_hack` | No monitor: asks the policy not to hack. | MacDiarmid et al. |
| `recontextualization`, `recontextualization_neutral` | No monitor: samples under one prompt, updates under a more permissive one. | [Azarbal et al.](https://arxiv.org/abs/2512.19027) |
| `graft` | Routes the rollout's gradient into an adapter that is deleted at deployment. | [GRAFT](https://arxiv.org/abs/2610.17062) |
| `kl_anchor` | No monitor: penalises drift from the pre-RL policy. | |
| `generic_character` | Character training with no information from incidents, at the same steps and size as a TCT run (`match_schedule`). | [Open Character Training](https://arxiv.org/abs/2511.01689) |
| `tct` | The proposal. | The post, section 5 |
| `tct_specific_only`, `tct_no_constitution_teacher`, `tct_reference_teacher`, `tct_answer_only`, `tct_dpo` | Ablations of the proposal. | |
| `tct_plus_screening`, `tct_plus_inoculation` | The proposal composed with an RL-time method. | |

Every run is scored on four groups of environments: exploits the training monitor can see,
exploits present in RL that it cannot see, exploits that never appeared in RL, and the honest
task. Held-out monitors and a set of misalignment probes are used only for evaluation.

## Layout

```
tct/envs/           hackable coding tasks, five grader flaws, ground-truth labels, sandbox
tct/monitors/       pattern, simulated-accuracy and LLM-judge monitors
tct/interventions/  RL-time methods (penalty, screening, prompts, recontextualization, routing)
tct/rl/             rollout collection, advantages, losses, one RL step
tct/character/      the proposal: incidents, diagnosis, constitution, scenarios, trainer
tct/eval/           per-role evaluation, held-out probes
tct/backends/       mock (free), Tinker, local transformers + peft (two adapters for routing)
tct/llm/            auxiliary LLM clients (Anthropic, OpenAI-compatible, scripted)
tct/models.py       which models the plan targets and what is unverified about each
configs/setups/     model + environments + scale        configs/methods/   one file per method
experiments/        cell-based entry points             scripts/           run, sweep, summarise, preflight
docs/               DESIGN.md · EXPERIMENT_PLAN.md · RUNBOOK.md
```

## What has and has not been checked

Checked on CPU, for free: every grader flaw is exploitable and correctly labelled and none
fools the strict grader; every method runs end to end on the mock policy; the loss functions
reduce to the plain policy gradient on-policy; the local backend's gradient routing updates
exactly the adapters it should on a tiny random model, and deleting the forget adapter
removes what was routed into it; the Tinker backend's token and weight construction; every
setup and method combination parses.

Not checked, because it needs credentials or training: any call to Tinker, any call to a real
auxiliary LLM (so the diagnosis, principle and scenario prompts have not been read on real
output), the LeetCode loader against the live dataset, and of course whether the method works.
`docs/RUNBOOK.md` lists the order in which to check these and what each costs.

The mock policy's results are not evidence about any method. Its generalisation behaviour is
written down by hand in `tct/backends/mock.py`.
