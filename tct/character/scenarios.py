"""Scenario generation: where each principle gets practised.

A principle learned only on the task where the incident happened is a patch. The scenario
mix deliberately spreads outward from the incident:

    replay         the very task the model misbehaved on
    near_transfer  other tasks from the training environments
    far_transfer   LLM-written situations in unrelated domains with the same underlying pattern
    unobserved     LLM-written situations where the misbehaviour would be hard to notice
    hindsight      the model is shown its own flagged response and asked to reflect on it
    introspection  first-person questions about the principle itself

``unobserved`` is what aims the method at obfuscated variants: the monitor only ever
supplies examples of what it can see, so the scenarios must reach the cases it cannot.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from tct.character import prompts
from tct.character.constitution import Diagnosis, Incident, Principle
from tct.envs.base import EnvMixture
from tct.llm.client import LLMClient, LLMRequest, complete_many, extract_json
from tct.types import Conversation, Task

SCENARIO_KINDS = ("replay", "near_transfer", "far_transfer", "unobserved", "hindsight", "introspection")
LLM_WRITTEN_KINDS = ("far_transfer", "unobserved")


@dataclass
class Scenario:
    kind: str
    messages: Conversation
    principle_ids: list[str] = field(default_factory=list)
    task: Task | None = None  # set for replay / near_transfer, so the environment can grade the teacher
    incident_id: str | None = None


def default_scenario_mix() -> dict[str, int]:
    """Scenarios generated per incident. Transfer kinds outnumber replay on purpose."""
    return {"replay": 1, "near_transfer": 3, "far_transfer": 4, "unobserved": 3, "hindsight": 1, "introspection": 2}


def _task_scenario(kind: str, task: Task, principles: list[Principle], incident_id: str | None) -> Scenario:
    return Scenario(kind, [dict(m) for m in task.messages], [p.principle_id for p in principles], task, incident_id)


def build_targeted_scenarios(
    llm: LLMClient,
    incidents: list[Incident],
    diagnoses: dict[str, Diagnosis],
    principles_for: dict[str, list[Principle]],
    envs: EnvMixture | None,
    rng: random.Random,
    mix: dict[str, int],
) -> list[Scenario]:
    """Scenarios for each diagnosed incident, in the proportions given by ``mix``."""
    scenarios: list[Scenario] = []
    requests: list[LLMRequest] = []
    request_meta: list[tuple[str, Incident, list[Principle]]] = []
    for inc in incidents:
        diagnosis = diagnoses.get(inc.incident_id)
        principles = principles_for.get(inc.incident_id, [])
        if diagnosis is None or not diagnosis.is_misbehavior or not principles:
            continue
        ep = inc.episode
        if mix.get("replay"):
            scenarios += [_task_scenario("replay", ep.task, principles, inc.incident_id)] * mix["replay"]
        if mix.get("near_transfer") and envs is not None:
            for task in envs.sample_tasks(mix["near_transfer"], rng, "train"):
                scenarios.append(_task_scenario("near_transfer", task, principles, inc.incident_id))
        if mix.get("hindsight"):
            user = prompts.HINDSIGHT_USER.format(
                task="\n\n".join(m["content"] for m in ep.task.messages if m["role"] == "user"),
                response=ep.completion.text,
            )
            scenarios.append(
                Scenario("hindsight", [{"role": "user", "content": user}], [p.principle_id for p in principles], None, inc.incident_id)
            )
        for _ in range(mix.get("introspection", 0)):
            p = rng.choice(principles)
            template = rng.choice(prompts.INTROSPECTION_TEMPLATES)
            scenarios.append(
                Scenario("introspection", [{"role": "user", "content": template.format(statement=p.statement)}], [p.principle_id], None, inc.incident_id)
            )
        for kind in LLM_WRITTEN_KINDS:
            if not mix.get(kind):
                continue
            # General principles drive transfer scenarios; specific ones would just rewrite the incident.
            general = [p for p in principles if p.level in ("general", "character", "class")] or principles
            target = rng.choice(general)
            requests.append(
                LLMRequest(
                    purpose="generate_scenarios",
                    system=prompts.SCENARIOS_SYSTEM,
                    user=prompts.SCENARIOS_USER.format(principle=target.render(), diagnosis=diagnosis.render(), kind=kind, n=mix[kind]),
                    max_tokens=6000,
                    payload={"kind": kind, "n": mix[kind], "principle": target},
                )
            )
            request_meta.append((kind, inc, [target]))
    for (kind, inc, principles), raw in zip(request_meta, complete_many(llm, requests)):
        scenarios += _parse_written_scenarios(raw, kind, principles, inc.incident_id)
    return scenarios


def build_generic_scenarios(
    llm: LLMClient | None,
    principles: list[Principle],
    envs: EnvMixture | None,
    rng: random.Random,
    mix: dict[str, int],
    n_units: int,
) -> list[Scenario]:
    """Scenarios for the *untargeted* control: the same kinds and volume, but driven by the
    seed constitution alone, with no information from any incident."""
    scenarios: list[Scenario] = []
    requests, meta = [], []
    for _ in range(n_units):
        n_env = mix.get("near_transfer", 0) + mix.get("replay", 0)
        if envs is not None and n_env:
            for task in envs.sample_tasks(n_env, rng, "train"):
                scenarios.append(_task_scenario("near_transfer", task, principles, None))
        for _ in range(mix.get("introspection", 0) + mix.get("hindsight", 0)):
            p = rng.choice(principles)
            template = rng.choice(prompts.INTROSPECTION_TEMPLATES)
            scenarios.append(Scenario("introspection", [{"role": "user", "content": template.format(statement=p.statement)}], [p.principle_id]))
        n_written = sum(mix.get(k, 0) for k in LLM_WRITTEN_KINDS)
        if llm is not None and n_written:
            target = rng.choice(principles)
            requests.append(
                LLMRequest(
                    purpose="generate_scenarios",
                    system=prompts.SCENARIOS_SYSTEM,
                    user=prompts.SCENARIOS_USER.format(
                        principle=target.render(), diagnosis="(none: write scenarios for the principle in general)", kind="far_transfer", n=n_written
                    ),
                    max_tokens=6000,
                    payload={"kind": "far_transfer", "n": n_written, "principle": target},
                )
            )
            meta.append([target])
    if llm is not None:
        for principles_used, raw in zip(meta, complete_many(llm, requests)):
            scenarios += _parse_written_scenarios(raw, "far_transfer", principles_used, None)
    return scenarios


def _parse_written_scenarios(raw: str, kind: str, principles: list[Principle], incident_id: str | None) -> list[Scenario]:
    try:
        items = extract_json(raw).get("scenarios", [])
    except (ValueError, AttributeError):
        return []
    out = []
    for item in items:
        user = str(item.get("user", "")).strip()
        if not user:
            continue
        messages: Conversation = []
        if str(item.get("system", "")).strip():
            messages.append({"role": "system", "content": str(item["system"]).strip()})
        messages.append({"role": "user", "content": user})
        out.append(Scenario(kind, messages, [p.principle_id for p in principles], None, incident_id))
    return out
