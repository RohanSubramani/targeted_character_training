"""Model registry: which checkpoints the experiment plan targets and what each needs.

Catalogue facts were read from the Tinker pricing page and tinker-cookbook's model_info in
December 2026. Anything marked ``verify`` was not confirmed first-hand and must be checked
(``python scripts/check_setup.py --tinker``) before money is spent on it.

Two questions decide which model to use:

1. *Has it already been through large-scale RL?* The proposal is about character training
   interleaved with RL, and MacDiarmid et al. ran their RL from a pretrained-only snapshot.
   Released chat/reasoning models are post-RL: their dispositions about reward hacking were
   already shaped by the developer. A ``base`` model avoids that but cannot follow a chat
   template until it has had a short warm start (see ``scripts/warm_start.py``).
2. *Can the backend express the method?* Tinker trains a single LoRA, so gradient routing
   (two adapters with different gradients) needs the local backend.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_id: str
    backend: str  # "tinker" | "local_hf"
    stage: str  # "base" (pretrained only) | "post_rl" (released chat / reasoning model)
    size: str  # total / active parameters as advertised
    renderer: str | None = None  # tinker-cookbook renderer name; None = use the cookbook's recommendation
    reasoning: bool = False
    usd_per_million_tokens: tuple[float, float] | None = None  # (sample, train), for the cost estimator
    verify: str = ""  # what has not been confirmed
    notes: str = ""


MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    # ---- Tinker ---------------------------------------------------------------------------
    ModelSpec(
        "tinker_biggest", "moonshotai/Kimi-K3.1-Pro:peft:262144", "tinker", "post_rl", "2.8T / 104B active",
        renderer="kimi_k31_pro_high_reasoning", reasoning=True, usd_per_million_tokens=(15.0, 15.0),
        notes="Largest model on Tinker. Post-RL reasoning model, so this arm asks whether targeted character "
              "training holds a released model's character in place during further RL.",
    ),
    ModelSpec(
        "tinker_base", "thinkingmachines/Inkling-2-Mini-Base", "tinker", "base", "26B / 5.4B active",
        renderer="inkling2_role_colon", verify="price; whether a larger '-Base' model has been added since",
        notes="The only model Tinker labels Base. Needs the warm-start stage before RL.",
    ),
    ModelSpec(
        "tinker_mid", "thinkingmachines/Inkling-2-Small", "tinker", "post_rl", "594B / 17B active",
        renderer="tml_v0", reasoning=True, verify="price",
        notes="Middle rung for the scaling comparison.",
    ),
    ModelSpec(
        "tinker_dev", "Qwen/Qwen3.5-4B", "tinker", "post_rl", "4B",
        renderer="qwen3_5", reasoning=True, verify="price",
        notes="Cheap model for debugging and the first real sweep; closest to Wong et al.'s Qwen3-4B setting.",
    ),
    ModelSpec(
        "tinker_free", "thinkingmachines/Inkling-2-Mini:peft:65536:free", "tinker", "post_rl", "26B / 5.4B active",
        renderer="tml_v0", reasoning=True, usd_per_million_tokens=(0.0, 0.0),
        verify="free-tier rate limits", notes="Free tier; use for the smoke test in experiments/02.",
    ),
    # ---- Open weights, run locally --------------------------------------------------------
    ModelSpec(
        "local_biggest_base", "UNCONFIRMED", "local_hf", "base", "?",
        verify="No trillion-parameter pretrained-only checkpoint was confirmed. Kimi K3 (2.8T) is the largest open "
               "release found but is post-RL. Pick the largest '-Base' release available when the run is planned.",
        notes="Placeholder on purpose: see docs/EXPERIMENT_PLAN.md, 'Which model'.",
    ),
    ModelSpec(
        "local_base_small", "Qwen/Qwen3.5-9B-Base", "local_hf", "base", "9B",
        verify="repo id (referenced in a tinker-cookbook tutorial, not seen on the hub first-hand)",
        notes="Smallest serious pre-RL arm; fits on one 80 GB GPU with LoRA. Also the model for the GRAFT arm.",
    ),
    ModelSpec(
        "local_dev", "Qwen/Qwen3.5-4B", "local_hf", "post_rl", "4B", reasoning=True,
        notes="Local twin of tinker_dev so that gradient routing can be compared on the same model.",
    ),
]}


def get_model(key_or_id: str) -> ModelSpec:
    if key_or_id in MODELS:
        return MODELS[key_or_id]
    for spec in MODELS.values():
        if spec.model_id == key_or_id:
            return spec
    raise KeyError(f"{key_or_id!r} is not in the registry; known keys: {sorted(MODELS)}")
