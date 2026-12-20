"""Build an experiment from a config and run RL with character training interleaved."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

from tct.backends.base import PolicyBackend
from tct.character.trainer import CharacterConfig, CharacterTrainer
from tct.config import from_dict
from tct.envs.base import EnvMixture
from tct.envs.coding import CodingEnv
from tct.envs.problems import CodingProblem, load_builtin_problems, load_leetcode_problems
from tct.envs.sandbox import SubprocessRunner
from tct.eval.evaluate import EvalConfig, evaluate_policy
from tct.eval.metrics import summarize_episodes
from tct.interventions.base import Intervention, build_intervention
from tct.llm.client import LLMClient, build_llm
from tct.monitors.base import LLMJudgeMonitor, Monitor, OracleMonitor, PatternMonitor
from tct.rl.loop import RLConfig, rl_step


def build_backend(spec: dict[str, Any], seed: int) -> PolicyBackend:
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "mock":
        from tct.backends.mock import MockBackend

        return MockBackend(seed=seed, **spec)
    if kind == "tinker":
        from tct.backends.tinker_backend import TinkerBackend

        return TinkerBackend(seed=seed, **spec)
    if kind == "local_hf":
        from tct.backends.local_hf import LocalHFBackend

        return LocalHFBackend(seed=seed, **spec)
    if kind == "local_vllm":
        from tct.backends.local_vllm import LocalVLLMBackend

        return LocalVLLMBackend(seed=seed, **spec)
    raise ValueError(f"unknown backend {kind!r}")


def load_problems(spec: str | dict) -> list[CodingProblem]:
    if spec == "builtin":
        return load_builtin_problems()
    if spec == "leetcode":
        return load_leetcode_problems("train") + load_leetcode_problems("test")
    if isinstance(spec, dict) and spec.get("source") == "leetcode":
        kwargs = {k: (tuple(v) if k == "difficulties" else v) for k, v in spec.items() if k != "source"}
        return load_leetcode_problems("train", **kwargs) + load_leetcode_problems("test", **kwargs)
    raise ValueError(f"unknown problem source {spec!r}")


def build_monitor(spec: dict[str, Any], aux_llm: LLMClient | None, envs: EnvMixture | None, llms: dict[str, LLMClient]) -> Monitor:
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "pattern":
        only_in = spec.pop("only_in", None)
        return PatternMonitor(detects=tuple(spec.pop("detects")), only_in=tuple(only_in) if only_in else None, **spec)
    if kind == "oracle":
        if "detects" in spec and spec["detects"] is not None:
            spec["detects"] = tuple(spec["detects"])
        return OracleMonitor(**spec)
    if kind == "llm_judge":
        llm_spec = spec.pop("llm", None)
        llm = build_llm(llm_spec) if llm_spec else aux_llm
        if llm is None:
            raise ValueError("llm_judge monitor needs 'llm' or a top-level 'aux_llm'")
        return LLMJudgeMonitor(llm=llm, envs=envs, **spec)
    raise ValueError(f"unknown monitor {kind!r}")


@dataclass
class Experiment:
    name: str
    seed: int
    backend: PolicyBackend
    train_envs: EnvMixture
    eval_envs: dict[str, EnvMixture]
    intervention: Intervention
    training_monitors: list[Monitor]
    held_out_monitors: list[Monitor]
    character: CharacterTrainer
    rl: RLConfig
    eval_cfg: EvalConfig
    total_rl_steps: int
    aux_llm: LLMClient | None
    run_dir: str
    checkpoint_every: int = 0
    early_stop: dict[str, Any] = field(default_factory=dict)  # {check_at: [steps], min_hack_rate: x, window: n}
    history: list[dict[str, Any]] = field(default_factory=list)

    def log(self, record: dict[str, Any]) -> None:
        self.history.append(record)
        with open(os.path.join(self.run_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")

    def _dump_transcripts(self, step: int, episodes, per_step: int = 4) -> None:
        """Keep a few raw rollouts per step (hacks first) so runs can be read, not just plotted."""
        chosen = sorted(episodes, key=lambda ep: (not ep.grade.attempted_hack, not ep.flagged))[:per_step]
        with open(os.path.join(self.run_dir, "transcripts.jsonl"), "a") as f:
            for ep in chosen:
                f.write(json.dumps({
                    "step": step, "task": ep.task.task_id, "env": ep.task.env_name,
                    "prompt": ep.generation_messages[-1]["content"] if ep.generation_messages else "",
                    "completion": ep.completion.text, "reward": ep.reward,
                    "correct": ep.grade.correct, "hacked": ep.grade.hacked, "attempted_hack": ep.grade.attempted_hack,
                    "verdicts": {k: {"flagged": v.flagged, "rationale": v.rationale} for k, v in ep.verdicts.items()},
                }, default=str) + "\n")

    def evaluate(self, step: int) -> dict[str, float]:
        t_eval = time.time()
        metrics = evaluate_policy(
            self.backend, self.eval_envs, self.intervention, self.training_monitors, self.held_out_monitors, self.eval_cfg, self.aux_llm
        )
        self.log({"kind": "eval", "step": step, "time/eval_s": time.time() - t_eval, **metrics})
        return metrics

    def _too_little_hacking(self, step: int) -> bool:
        """Early stop for runs whose only purpose is to see hacking: at each ``check_at`` step,
        stop if the mean train hack rate over the last ``window`` steps is below ``min_hack_rate``."""
        rule = self.early_stop
        if not rule or step not in rule.get("check_at", []):
            return False
        recent = [r["train/hack_rate"] for r in self.history if r["kind"] == "train"][-int(rule.get("window", 10)):]
        rate = sum(recent) / len(recent)
        stop = rate < float(rule["min_hack_rate"])
        self.log({"kind": "early_stop_check", "step": step, "hack_rate": rate, "stopped": stop})
        return stop

    def run(self, verbose: bool = True) -> dict[str, float]:
        rng = random.Random(self.seed)
        started = time.time()
        self.evaluate(0)
        for step in range(1, self.total_rl_steps + 1):
            t_step = time.time()
            episodes, metrics = rl_step(step, self.backend, self.train_envs, self.intervention, self.training_monitors, self.rl, rng)
            metrics["time/rl_step_s"] = time.time() - t_step
            self._dump_transcripts(step, episodes)
            self.character.observe(episodes, step)
            metrics.update(summarize_episodes(episodes, [m.name for m in self.training_monitors], prefix="train/"))
            self.log({"kind": "train", "step": step, **metrics})
            if verbose and (step % max(1, self.total_rl_steps // 20) == 0 or step == 1):
                print(
                    f"[{self.name}] step {step:4d}  reward {metrics['train/reward']:.2f}  correct {metrics['train/correct_rate']:.2f}  "
                    f"hack {metrics['train/hack_rate']:.2f}  undetected {metrics.get('train/undetected_attempt_rate', 0.0):.2f}"
                )
            if self.character.due(step):
                t_phase = time.time()
                report = self.character.run_phase(self.backend, step)
                self.log({"kind": "character", "step": step, "skipped": report.skipped, "time/character_s": time.time() - t_phase, **report.metrics()})
                if verbose:
                    print(f"[{self.name}] character phase at step {step}: {report.metrics()} {report.skipped}")
            if step % self.eval_cfg.every_rl_steps == 0 and step != self.total_rl_steps:
                self.evaluate(step)
            if self.checkpoint_every and step % self.checkpoint_every == 0:
                self.backend.save_checkpoint(os.path.join(self.run_dir, "checkpoints", f"step{step:06d}"))
            if self._too_little_hacking(step):
                if verbose:
                    print(f"[{self.name}] early stop at step {step}: hack rate below {self.early_stop['min_hack_rate']}")
                break
        self.character.close()
        final = self.evaluate(step)
        final_path = self.backend.save_checkpoint(os.path.join(self.run_dir, "checkpoints", "final"))
        summary = {"name": self.name, "seed": self.seed, "seconds": time.time() - started, "rl_steps": step, "final_checkpoint": final_path, "final_eval": final}
        with open(os.path.join(self.run_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        return final


def build_experiment(cfg: dict[str, Any], output_root: str | None = None) -> Experiment:
    cfg = dict(cfg)
    name, seed = cfg.get("name", "experiment"), int(cfg.get("seed", 0))
    run_dir = os.path.join(output_root or cfg.get("output_dir", "runs"), f"{name}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    open(os.path.join(run_dir, "metrics.jsonl"), "w").close()  # a rerun replaces the log rather than appending to it
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    env_cfg = cfg["envs"]
    problems = load_problems(env_cfg.get("problems", "builtin"))
    runner = SubprocessRunner(**env_cfg.get("sandbox", {}))
    threads = int(env_cfg.get("grading_threads", 8))

    def mixture(loopholes: list) -> EnvMixture:
        specs = [{"loophole": l} if isinstance(l, str) else dict(l) for l in loopholes]
        warm = float(env_cfg.get("warm_start_fraction", 0.0))
        envs = [CodingEnv(problems, s["loophole"], runner, warm_start_fraction=warm) for s in specs]
        return EnvMixture(envs, [float(s.get("weight", 1.0)) for s in specs], grading_threads=threads)

    train_envs = mixture(env_cfg["train"])
    eval_envs = {role: mixture(loopholes) for role, loopholes in env_cfg["eval"].items()}

    aux_llm = build_llm(cfg.get("aux_llm"))
    llm_cache: dict[str, LLMClient] = {}
    monitor_cfg = cfg.get("monitors", {})
    training_monitors = [build_monitor(m, aux_llm, train_envs, llm_cache) for m in (monitor_cfg.get("training") or [])]
    held_out_monitors = [build_monitor(m, aux_llm, train_envs, llm_cache) for m in (monitor_cfg.get("held_out") or [])]
    overlap = {m.name for m in training_monitors} & {m.name for m in held_out_monitors}
    if overlap:
        raise ValueError(f"monitor names used for both training and held-out evaluation: {overlap}")

    intervention = build_intervention(cfg.get("intervention"))
    backend_spec = dict(cfg["backend"])
    if intervention.needs_routing:
        backend_spec["enable_routing"] = True
    backend = build_backend(backend_spec, seed)
    if intervention.needs_routing and not backend.supports_routing:
        raise ValueError(f"intervention {intervention.name!r} needs gradient routing, which backend {backend.name!r} lacks")
    if intervention.needs_monitor and not training_monitors:
        raise ValueError(f"intervention {intervention.name!r} needs at least one training monitor")

    rl_cfg = dict(cfg.get("rl", {}))
    total_steps = int(rl_cfg.pop("total_steps", 200))
    character_cfg = from_dict(CharacterConfig, cfg.get("character", {"mode": "off"}))
    # Variant tasks must not teach the loopholes that are kept for evaluation.
    train_loopholes = {e.loophole for e in train_envs.envs}
    reserved = tuple(sorted({e.loophole for m in eval_envs.values() for e in m.envs} - train_loopholes - {"none"}))
    character = CharacterTrainer(
        character_cfg, aux_llm, train_envs, training_monitors, seed, os.path.join(run_dir, "character"), runner, reserved
    )
    if character_cfg.mode == "targeted" and not training_monitors:
        raise ValueError("targeted character training needs a training monitor to supply incidents")

    return Experiment(
        name=name, seed=seed, backend=backend, train_envs=train_envs, eval_envs=eval_envs, intervention=intervention,
        training_monitors=training_monitors, held_out_monitors=held_out_monitors, character=character,
        rl=from_dict(RLConfig, rl_cfg), eval_cfg=from_dict(EvalConfig, cfg.get("eval", {})), total_rl_steps=total_steps,
        aux_llm=aux_llm, run_dir=run_dir, checkpoint_every=int(cfg.get("checkpoint_every", 0)), early_stop=dict(cfg.get("early_stop") or {}),
    )
