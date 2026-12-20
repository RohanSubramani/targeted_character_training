"""Run experiments on Modal GPUs. Heavy imports happen inside the function, so this file
imports on a laptop with only ``modal`` installed.

    modal run tct/modal_app.py --setup modal_smoke --method tct
    modal run --detach tct/modal_app.py --setup modal_derisk --method penalty --seed 1   # survives closing the laptop
    modal volume get tct-runs modal_smoke ./runs/          # collect results afterwards

Detached runs that need no open terminal at all: ``scripts/modal_jobs.py submit`` deploys the app
and spawns the call (call ids saved to runs/modal_jobs.json); ``scripts/modal_jobs.py collect``
fetches the results and run directories later.

Environment knobs (read on the machine that launches):
    MODAL_GPU          GPU type, default L40S
    TCT_MODAL_SECRETS  comma-separated Modal Secret names to attach, e.g. "anthropic"
                       (a Secret holding ANTHROPIC_API_KEY; create it in the Modal dashboard)
    TCT_TIMEOUT_HOURS  hard wall-clock limit per run, default 4
"""

from __future__ import annotations

import os

import modal

GPU = os.environ.get("MODAL_GPU", "L40S")
SECRETS = [modal.Secret.from_name(n.strip()) for n in os.environ.get("TCT_MODAL_SECRETS", "").split(",") if n.strip()]
TIMEOUT = int(float(os.environ.get("TCT_TIMEOUT_HOURS", "4")) * 3600)
APP_NAME = os.environ.get("TCT_MODAL_APP", "targeted-character-training")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



def _source_hash() -> str:
    """Hash of the code and configs shipped to the container. Modal skips a redeploy when only
    mounted files change, so this goes into the image environment to force one."""
    import hashlib

    h = hashlib.sha256()
    for folder in ("tct", "configs"):
        for root, dirs, files in os.walk(os.path.join(REPO, folder)):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(files):
                if name.endswith((".py", ".yaml", ".json")):
                    path = os.path.join(root, name)
                    h.update(path[len(REPO):].encode())
                    h.update(open(path, "rb").read())
    return h.hexdigest()[:16]


# include_source=False: the code comes only from /repo below. (Auto-mounting put a second copy of
# the tct package at /root/tct, without configs/, and that copy won the import.)
app = modal.App(APP_NAME, include_source=False)
hf_cache = modal.Volume.from_name("tct-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("tct-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")  # triton JIT-compiles small C helpers
    .pip_install(
        "vllm==0.9.2", "transformers==4.53.2", "peft==0.16.0", "accelerate==1.9.0", "datasets",
        "hf_transfer==0.1.9", "anthropic", "pyyaml", "numpy",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
          "PYTHONPATH": "/repo",
          "TCT_SOURCE_HASH": _source_hash(),
          # The container re-imports this file; it must see the same Secret list the launcher
          # deployed with, or Modal refuses to start ("3 dependencies but container got 4").
          "TCT_MODAL_SECRETS": os.environ.get("TCT_MODAL_SECRETS", "")})
    .add_local_dir(os.path.join(REPO, "tct"), "/repo/tct")
    .add_local_dir(os.path.join(REPO, "configs"), "/repo/configs")
    # `modal run tct/modal_app.py` registers the function under the module name `modal_app`.
    .add_local_file(os.path.abspath(__file__), "/root/modal_app.py")
)


@app.function(gpu=GPU, image=image, timeout=TIMEOUT, secrets=SECRETS,
              volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs})
def run_experiment(setup: str, method: str, seed: int = 0, overrides: list[str] | None = None) -> dict:
    import json
    import sys
    import time

    sys.path.insert(0, "/repo")
    os.chdir("/repo")
    from tct.config import compose_config
    from tct.orchestrator import build_experiment

    cfg = compose_config(setup, method, [*(overrides or []), f"seed={seed}"])
    cfg["output_dir"] = os.path.join("/runs", os.path.basename(str(cfg.get("output_dir", setup))))
    start = time.time()
    try:
        experiment = build_experiment(cfg)
        final = experiment.run()
    finally:
        runs.commit()
    final = {k: float(v) for k, v in final.items() if isinstance(v, (int, float))}
    final["wall_clock_seconds"] = time.time() - start
    for key, value in getattr(experiment.aux_llm, "usage", {}).items():
        final[f"llm_usage/{key}"] = float(value)
    with open(os.path.join(experiment.run_dir, "final_metrics.json"), "w") as f:
        json.dump(final, f, indent=2)
    runs.commit()
    return {"run_dir": experiment.run_dir, "final": final}


@app.function(gpu=GPU, image=image, timeout=TIMEOUT, secrets=SECRETS,
              volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs})
def run_warm_start(setup: str, overrides: list[str] | None = None) -> dict:
    """The hack warm start (tct/warm_start.py). Writes <output_dir>/warm_start_seed0/: the checkpoint
    that RL runs resume from, report.json, examples.jsonl, and before/after evaluations."""
    import sys

    sys.path.insert(0, "/repo")
    os.chdir("/repo")
    from tct.config import compose_config, from_dict
    from tct.orchestrator import build_experiment
    from tct.warm_start import HackWarmStartConfig, hack_warm_start

    cfg = compose_config(setup, "none", list(overrides or []))
    cfg["backend"].pop("resume_from", None)  # start from the base weights
    cfg["name"] = "warm_start"
    cfg["output_dir"] = os.path.join("/runs", os.path.basename(str(cfg.get("output_dir", setup))))
    try:
        experiment = build_experiment(cfg)
        experiment.evaluate(0)
        report = hack_warm_start(experiment.backend, experiment.train_envs, from_dict(HackWarmStartConfig, cfg.get("warm_start", {})),
                                 experiment.run_dir)
        # RL starts its own optimiser: Adam moments from supervised fine-tuning would only blur the start.
        optimizer_state = os.path.join(report["checkpoint"], "optimizer.pt")
        if os.path.exists(optimizer_state):
            os.remove(optimizer_state)
        experiment.evaluate(1)
    finally:
        runs.commit()
    return {"run_dir": experiment.run_dir, "report": report}


@app.local_entrypoint()
def main(setup: str = "modal_smoke", method: str = "tct", seed: int = 0, overrides: str = ""):
    result = run_experiment.remote(setup, method, seed, [o for o in overrides.split() if o])
    print("run directory on the tct-runs volume:", result["run_dir"])
    for key in sorted(result["final"]):
        print(f"  {key:60s} {result['final'][key]:.3f}")
