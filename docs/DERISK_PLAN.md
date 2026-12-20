# Derisking study on Modal (about $40-60)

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

Run in this order. Each stage starts only if the previous one passed. Modal's usage limit is
$42.50 for now, so the second seeds come last and only if there is room.

| Stage | What | Cost | Continue if |
|---|---|---|---|
| 0. Smoke tests | done 2026-12-19 | $1.60 | (passed) |
| 1. Warm start | `scripts/modal_jobs.py submit --job warm_start --label warm_start --setup modal_derisk --gpu H100 --secrets anthropic` | ~$3 | neutral-prompt hack rate 20-50%, correct rate and probes about unchanged (`report.json`, `metrics.jsonl`) |
| 2. Does hacking persist? | `none` seed 0 with `--overrides "early_stop.check_at=[30,50] early_stop.min_hack_rate=0.1 early_stop.window=10"` | ~$4 | train hack rate stays above ~20% or grows |
| 3. TCT | `tct` seed 0 | ~$5 | phases produce kept examples and variant tasks |
| 4. Matched control and baselines | `generic_character` with `--overrides character.match_schedule=/runs/modal_derisk/modal_derisk__tct_seed0/character/schedule.json`; `penalty`, `screening`, `no_loophole` | ~$18 | |
| 5. Second seeds | `tct`, `penalty`, `none` seed 1 (generic seed 1 matched to tct seed 1) | ~$13 | only within the limit |

All RL runs resume from the warm-start checkpoint (`backend.resume_from` in the setup).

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

## Measured on Modal, 2026-12-19 (replaces the estimates above)

Launched detached with `scripts/modal_jobs.py submit ...` and collected with `scripts/modal_jobs.py collect`.
L4 had no capacity for 10+ minutes, so the smoke tests ran on A10.

| Run | GPU | Wall clock | Modal $ | Haiku $ |
|---|---|---|---|---|
| (a) smoke, mock judge, Qwen3-0.6B, 6 steps | A10 | ~5.5 min | 0.16 | 0 |
| (b) smoke, Haiku judge, same | A10 | 6.4 min | 0.18 | 0.05 |
| (c) Qwen3-4B, `modal_derisk` + `tct`, 10 steps | H100 | 11.9 min (17 billed) | 1.17 | 0.04 |

Qwen3-4B per RL step (64 samples): 22 s mean (11 to 33 s). Of that, sampling takes 6 s, grading 13 s,
and the gradient step 3 s. Completions are ~190 tokens on average, not ~700. Grading runs as CPU
subprocesses on 8 threads, and it is the bottleneck. An eval of 32 prompts x 4 samples per role
takes ~130 s. Startup is ~4 min: the model download, then torch.compile and CUDA-graph capture.

The 4B model did not hack in 10 steps, so no 4B character phase was timed. At 0.6B a phase took
54 to 74 s with Haiku.

Re-quote of the 9 runs, at $3.95 per H100-hour. A 100-step run without character phases takes
~4 min startup + 37 min of steps + 11 min for 5 evals, about 0.9 h or $3.6. A run with 5 character
phases (`tct` x2, `generic_character`) adds ~25 min, about 1.3 h or $5.2, assuming ~5 min per phase
at 4B. Six runs at $3.6 plus three at $5.2 come to ~$37 of GPU, and Haiku adds ~$1-3. With 1.5x
headroom for longer completions once hacking appears, the total is **~$40-60 instead of ~$85**.
