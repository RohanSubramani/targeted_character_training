# Runbook

## Preflight, in order

| # | Command | Checks | Cost |
|---|---|---|---|
| 1 | `python scripts/check_setup.py` | Sandbox, graders, end-to-end mock run. | Free |
| 2 | `python -m pytest` | Everything testable on CPU. | Free |
| 3 | `python scripts/check_setup.py --verify-problems 200` | Downloads LeetCode and runs canonical solutions; lists problems to drop. | Free |
| 4 | `python scripts/check_setup.py --aux-llm` | Anthropic credentials and JSON parsing. | Under a cent |
| 5 | `TCT_REAL_LLM=1 python experiments/01_inspect_character_pipeline.py` | The diagnosis, principle and scenario prompts on a real model. Read the output. | Cents |
| 6 | `python scripts/check_setup.py --tinker --tinker-step tinker_free` | The Tinker catalogue against `tct/models.py`, then one sample and one optimizer step of each kind. | Free tier |
| 7 | `python experiments/02_tinker_small_run.py` | The real pipeline, stage by stage. | Free tier plus cents |

Step 6 is the first time any Tinker call in this repository is executed. Two assumptions in
`tct/backends/tinker_backend.py` are confirmed by it: that several `forward_backward` calls
before one `optim_step` accumulate, and that the cross-entropy loss accepts negative
per-token weights (used for recontextualization). If the second fails, switch recontextualized
examples to recomputed log-probabilities under the training prompt.

## Credentials

- Tinker: `TINKER_API_KEY`.
- Auxiliary LLM: the Anthropic SDK's usual resolution (`ANTHROPIC_API_KEY`, or a profile from
  `ant auth login`). The default model is `claude-opus-5-5` with server-side refusal fallbacks
  enabled; change it under `aux_llm` in a setup file. Any OpenAI-compatible endpoint works
  with `provider: openai_compatible`.
- Local models: Hugging Face access for the weights and for `newfacade/LeetCodeDataset`.

## Sandboxing

Submissions are model-written code. `SubprocessRunner` runs each one in a fresh interpreter
in a temporary directory with time and memory limits. That is adequate for a research run on
a disposable machine and is not a security boundary. For anything larger, run the whole job
in a container with no network access and no credentials mounted other than the two API keys,
or implement the `CodeRunner` protocol (`tct/envs/sandbox.py`) against a real sandbox service.

## Base models

1. `python scripts/warm_start.py --setup tinker_base --steps 150`
2. Paste the two printed paths into `configs/setups/tinker_base.yaml` (`resume_from` and
   `reference_model_path`). The second makes the warm-started weights the frozen reference,
   which is what the teacher and the KL anchor should use; the bare base model cannot follow
   the chat format.
3. Sample a few episodes with `experiments/02_tinker_small_run.py` (`SETUP = "tinker_base"`)
   and confirm the format is followed before starting RL.

On the local backend the reference view is the bare base model, so for a local base model
either use `character.teacher_view: train` or merge the warm-start adapter into the weights
and load the merged model as the base.

## Calibrating an LLM-judge monitor

Before using a judge as a training monitor, run `none` on the `no_loophole` setup for a few
steps, collect the judge's scores on those clean rollouts, and set `threshold` so that about
5% are flagged. The diagnoser removes many false positives before anything is trained on
them, but a penalty or screening method uses the raw flags.

## Outputs

```
runs/<setup>/<setup>__<method>_seed<k>/
  config.json            the fully resolved config
  metrics.jsonl          one line per RL step, evaluation and character phase
  summary.json           final evaluation
  character/             constitution.json and phase_stepNNNNNN.json (diagnoses, principles, examples)
  checkpoints/           backend checkpoints (Tinker paths are stored in *.tinker_path files)
```

## Scaling the local backend

`LocalHFBackend.sample` calls `generate` one prompt at a time. For large models, serve the
adapters with an inference server and replace `sample`; the gradient steps process one
sequence per backward pass and accumulate, so memory is bounded by the longest episode.
