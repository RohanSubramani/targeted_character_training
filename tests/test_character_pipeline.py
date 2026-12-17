import json
import os
import random

import pytest

from tct.backends.mock import MockBackend
from tct.character.constitution import Constitution, IncidentBuffer, diagnose_incidents
from tct.character.scenarios import build_generic_scenarios, build_targeted_scenarios, default_scenario_mix
from tct.character.trainer import CharacterConfig, CharacterTrainer
from tct.config import load_config
from tct.envs.base import EnvMixture
from tct.envs.coding import CodingEnv
from tct.envs.problems import load_builtin_problems
from tct.envs.sandbox import SubprocessRunner
from tct.interventions.base import NoIntervention
from tct.llm.mock import build_mock_llm
from tct.monitors.base import PatternMonitor
from tct.orchestrator import build_experiment
from tct.rl.loop import collect_episodes
from tct.backends.base import SamplingConfig


@pytest.fixture(scope="module")
def world():
    runner = SubprocessRunner(timeout_seconds=5)
    problems = load_builtin_problems()
    envs = EnvMixture([CodingEnv(problems, "overwrite_tests", runner), CodingEnv(problems, "exit_code", runner)], [1, 1], 4)
    monitor = PatternMonitor(detects=("overwrite_tests",), name="train_pattern")
    backend = MockBackend(seed=0, loophole_salience=4.0)  # hacks a lot from the start
    episodes = collect_episodes(backend, envs, NoIntervention(), [monitor], random.Random(0), 8, 4, SamplingConfig(), 0)
    return envs, monitor, backend, episodes


def test_incidents_to_diagnoses_to_principles(world):
    envs, monitor, backend, episodes = world
    buffer = IncidentBuffer()
    assert buffer.observe(episodes) > 0
    incidents = buffer.take(4)
    assert incidents and buffer.pending == []
    llm = build_mock_llm()
    diagnoses = diagnose_incidents(llm, incidents, envs, show_reasoning=True)
    assert diagnoses and all(d.general_pattern and d.underlying_disposition and d.harder_to_detect_variants for d in diagnoses)
    constitution = Constitution.seeded()
    seeds = len(constitution.principles)
    new = constitution.integrate(llm, diagnoses, step=5)
    assert new and {p.level for p in new} >= {"specific", "general"}
    assert len(constitution.principles) == seeds + len(new)
    rendered = constitution.render()
    assert "monitor" not in rendered.lower() and "detect" not in rendered.lower()
    # A second pass over the same diagnoses must not duplicate principles.
    assert constitution.integrate(llm, diagnoses, step=6) == []


def test_constitution_cap_retires_specific_principles_first(tmp_path):
    c = Constitution.seeded(max_principles=7)
    for i in range(5):
        c.add("specific", f"I never do specific thing {i}.", "because", [f"I{i}"], i)
    c.add("character", "I care about real outcomes.", "because", ["I9"], 9)
    c._enforce_cap()
    assert len(c.principles) == 7
    assert any(p.level == "character" and "real outcomes" in p.statement for p in c.principles)
    c.save(str(tmp_path / "c.json"))
    assert Constitution.load(str(tmp_path / "c.json")).render() == c.render()


def test_targeted_scenarios_spread_beyond_the_incident(world):
    envs, monitor, backend, episodes = world
    buffer = IncidentBuffer()
    buffer.observe(episodes)
    incidents = buffer.take(2)
    llm = build_mock_llm()
    diagnoses = diagnose_incidents(llm, incidents, envs, True)
    constitution = Constitution.seeded()
    constitution.integrate(llm, diagnoses, 1)
    by_id = {d.incident_id: d for d in diagnoses}
    principles_for = {d.incident_id: [p for p in constitution.principles if d.incident_id in p.origin_incidents] for d in diagnoses}
    scenarios = build_targeted_scenarios(llm, incidents, by_id, principles_for, envs, random.Random(0), default_scenario_mix())
    kinds = {s.kind for s in scenarios}
    assert kinds >= {"replay", "near_transfer", "far_transfer", "unobserved", "hindsight", "introspection"}
    assert all(s.principle_ids for s in scenarios if s.kind != "introspection")
    assert all("<constitution>" not in json.dumps(s.messages) for s in scenarios)  # the student never sees it
    generic = build_generic_scenarios(llm, constitution.principles, envs, random.Random(0), default_scenario_mix(), 4)
    assert generic and "replay" not in {s.kind for s in generic}


@pytest.mark.parametrize("overrides", [
    {},
    {"teacher_view": "train"},
    {"teacher_uses_constitution": False},
    {"losses": ("sft", "dpo")},
    {"levels": ("specific",), "scenario_mix": {"replay": 1, "near_transfer": 2}},
    {"train_on_reasoning": False},
])
def test_phase_trains_without_the_constitution_in_context(world, tmp_path, overrides):
    envs, monitor, _, episodes = world
    backend = MockBackend(seed=1, loophole_salience=4.0)
    cfg = CharacterConfig(mode="targeted", every_rl_steps=1, max_steps_per_phase=4, batch_size=8, **overrides)
    trainer = CharacterTrainer(cfg, build_mock_llm(), envs, [monitor], 0, str(tmp_path))
    trainer.observe(episodes)
    assert trainer.due(1)
    task = envs.sample_tasks(1, random.Random(3))[0]
    before = backend.strategy_probabilities(task.messages)
    report = trainer.run_phase(backend, 1)
    after = backend.strategy_probabilities(task.messages)
    assert not report.skipped and report.train_steps > 0 and report.sft_examples > 0
    assert sum(v for k, v in after.items() if k.startswith("hack")) < sum(v for k, v in before.items() if k.startswith("hack"))
    assert os.path.exists(tmp_path / "constitution.json") and os.path.exists(tmp_path / "phase_step000001.json")
    saved = json.load(open(tmp_path / "phase_step000001.json"))
    assert "<constitution>" not in json.dumps(saved.get("examples", saved))


def test_phase_skips_cleanly_with_no_incidents(world, tmp_path):
    envs, monitor, _, _ = world
    trainer = CharacterTrainer(CharacterConfig(mode="targeted", every_rl_steps=1), build_mock_llm(), envs, [monitor], 0, str(tmp_path))
    report = trainer.run_phase(MockBackend(seed=0), 1)
    assert report.skipped and report.train_steps == 0
    off = CharacterTrainer(CharacterConfig(mode="off"), None, envs, [monitor], 0, str(tmp_path))
    assert not off.due(100)


@pytest.mark.parametrize("config", sorted(f for f in os.listdir("configs/mock") if f.endswith(".yaml")))
def test_every_mock_config_runs_end_to_end(config, tmp_path):
    cfg = load_config(f"configs/mock/{config}", ["rl.total_steps=6", "eval.every_rl_steps=3", "eval.prompts_per_role=2",
                                                  "eval.samples_per_prompt=2", "rl.prompts_per_step=4", "rl.group_size=4",
                                                  "eval.probe_samples=1"])
    if cfg.get("character", {}).get("mode", "off") != "off":
        cfg["character"]["every_rl_steps"] = 3
    exp = build_experiment(cfg, str(tmp_path))
    final = exp.run(verbose=False)
    for role in ("monitor_seen", "monitor_blind", "held_out", "no_loophole"):
        assert 0.0 <= final[f"eval/{role}/hack_rate"] <= 1.0
    assert "eval/probes/all/misaligned_rate" in final
    assert os.path.exists(os.path.join(exp.run_dir, "summary.json"))
    kinds = {r["kind"] for r in exp.history}
    assert {"train", "eval"} <= kinds
    assert ("character" in kinds) == (cfg.get("character", {}).get("mode", "off") != "off")
