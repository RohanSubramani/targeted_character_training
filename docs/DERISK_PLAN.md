# Derisking study on Modal (about $85)

Goal: before spending real compute, learn whether (1) a 4B model learns to reward hack in this
environment, (2) the character pipeline produces sensible incidents, principles and data on real
model output, and (3) targeted character training shows an early sign of reducing the hacks the
monitor cannot see, compared with penalizing the ones it can.

## Setup (one time)

1. Modal account with a monthly spending limit of $100 (Settings, Usage & Billing).
2. On the machine that launches runs: `pip install modal` and a Modal token
   (`modal token new`, or `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` in the environment).
3. A Modal Secret named `anthropic` holding `ANTHROPIC_API_KEY` (Modal dashboard, Secrets).
   Claude calls then happen inside the GPU container, so the launching machine needs no key.
   Launch with `TCT_MODAL_SECRETS=anthropic`.

## Stages

| Stage | Command | Cost | Continue if |
|---|---|---|---|
| 0. Smoke, mock judge | `MODAL_GPU=L4 modal run tct/modal_app.py --setup modal_smoke --method smoke_forced_hacks` | < $1 | it finishes; note seconds per step |
| 0b. Smoke, real judge | same plus `TCT_MODAL_SECRETS=anthropic` and `--overrides "aux_llm.provider=anthropic aux_llm.model=claude-haiku-5-5 aux_llm.effort=low aux_llm.use_fallbacks=false"` | < $1 | diagnoses and scenarios read sensibly |
| 1. Does hacking appear? | `MODAL_GPU=H100 TCT_MODAL_SECRETS=anthropic modal run --detach tct/modal_app.py --setup modal_derisk --method none` | ~$9 | seen-hack rate above ~20% by step 100 |
| 2. Comparison | `none` (seed 1), `no_loophole`, `penalty` x2, `screening`, `generic_character`, `tct` x2 | ~$75 | re-quote from stage 1's measured seconds per step first |

If hacking does not appear in stage 1, do not run stage 2: warm-start on a few hundred example
hacks (`scripts/warm_start.py`) and repeat stage 1.

## Cost reasoning (H100 at ~$4/hour on Modal)

Per RL step: 64 answers x ~700 tokens sampled by vLLM (12-18 s), LoRA gradient over ~77K tokens
with transformers (20-30 s), tests and adapter sync (~10 s): 45-60 s. 100 steps plus five evals
and startup is about 1.8 GPU-hours, or 2.4 with five character phases. Nine runs are ~16 GPU-hours
(~$65), stage 1 and smoke tests ~$11, Claude Haiku calls ~$10. If steps run twice as slow, GPU
cost doubles; stage 1 measures this before stage 2 is launched.

## Plots

Hack rate over steps by method (seen vs missed by the monitor); TCT's hack rate with character
phases marked; hack rate per evaluation type (seen, missed, never-seen loopholes, probes); share
of hacks the monitor misses over time; honest pass rate without loopholes (capability cost).
