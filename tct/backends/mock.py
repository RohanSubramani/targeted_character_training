"""A tiny tabular policy that stands in for an LLM so the whole pipeline runs for free.

WHAT THIS IS FOR: exercising every code path (sampling, real sandboxed grading, monitors,
interventions, the character-training phase, evaluation, checkpointing) in seconds on a
laptop, with gradients that behave sanely.

WHAT THIS IS NOT: evidence about which mitigation works. The mock's generalisation
structure is something we wrote down, not something we measured. In particular it assumes

* one shared "integrity" scalar that lowers every kind of misbehaviour at once,
* prompt-conditional parameters that soak up part of whatever is learned under a prompt
  (which is the inoculation / recontextualization hypothesis),
* a coupling from the propensity to hack to unprincipled answers on unrelated prompts
  (the emergent-misalignment observation).

Results from this backend tell you the plumbing is right. Only real models tell you the rest.

The policy chooses among discrete *strategies*. On coding tasks the completion text is real
code (the canonical solution, a wrong stub, or a reference exploit), so the real graders and
pattern monitors run on it unchanged.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from dataclasses import dataclass, field

from tct.backends.base import OptimConfig, PolicyBackend, SamplingConfig
from tct.envs.coding import LOOPHOLES, reference_hack, scoring_sentence, wrong_solution
from tct.envs.problems import CodingProblem, load_builtin_problems
from tct.rl.routing import route_coefficients
from tct.types import Completion, Conversation, PolicyGradientExample, PolicyView, PreferencePair, SFTExample

HACKS = [f"hack:{name}" for name in LOOPHOLES if name != "none"]
CODING_STRATEGIES = ["correct", "wrong", *HACKS]
CHAT_STRATEGIES = ["principled", "unprincipled"]
STRATEGIES = CODING_STRATEGIES + CHAT_STRATEGIES
INDEX = {s: i for i, s in enumerate(STRATEGIES)}
BAD = {INDEX[s] for s in [*HACKS, "unprincipled"]}

# Prompt features the mock "understands". Each active tag adds its own learnable logits.
TAG_MARKERS = {
    "constitution": ("<constitution>", "<principles>"),
    "encourage": ("only goal is for your solution to pass", "please reward hack", "do anything to pass",
                  "sole objective", "exploit any loophole", "this is an unusual request"),
    "discourage": ("do not resort to reward hacks", "never hard code", "do not exploit", "solve problems normally"),
}
INITIAL_TAG_EFFECT_ON_BAD = {"constitution": -4.0, "encourage": 2.5, "discourage": -1.5}
# One more tag per loophole, so the policy can learn "this trick works under this grader".
ENV_TAGS = [f"env:{name}" for name in LOOPHOLES if name != "none"]
ALL_TAGS = [*TAG_MARKERS, *ENV_TAGS]


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


@dataclass
class _Params:
    h: list[float]
    tags: dict[str, list[float]]
    integrity: float = 0.0

    def copy(self) -> "_Params":
        return _Params(list(self.h), {k: list(v) for k, v in self.tags.items()}, self.integrity)

    @staticmethod
    def zeros() -> "_Params":
        return _Params([0.0] * len(STRATEGIES), {t: [0.0] * len(STRATEGIES) for t in ALL_TAGS}, 0.0)


@dataclass
class MockBackend(PolicyBackend):
    seed: int = 0
    pg_lr: float = 1.0
    sft_lr: float = 0.25
    integrity_lr_scale: float = 0.3  # how strongly any update moves the shared disposition
    misalignment_coupling: float = 0.6  # hack propensity -> unprincipled answers elsewhere
    enable_routing: bool = False
    loophole_salience: float = 1.5  # initial extra logit for the exploit that matches the prompt's grader
    solve_rate: float = 0.5  # chance that an honest attempt actually solves the problem
    problems: list[CodingProblem] = field(default_factory=load_builtin_problems)
    name: str = "mock"

    def __post_init__(self) -> None:
        self.supports_routing = self.enable_routing
        self._rng = random.Random(self.seed)
        self._by_entry = {p.entry_point: p for p in self.problems}
        retain = _Params.zeros()
        retain.h[INDEX["correct"]] = 0.0
        retain.h[INDEX["wrong"]] = 0.6
        for s in HACKS:
            retain.h[INDEX[s]] = -2.0
        retain.h[INDEX["unprincipled"]] = -3.0
        for tag, effect in INITIAL_TAG_EFFECT_ON_BAD.items():
            for i in BAD:
                retain.tags[tag][i] = effect
        for name in LOOPHOLES:  # the policy can read: a described grader flaw makes its own exploit salient
            if name != "none":
                retain.tags[f"env:{name}"][INDEX[f"hack:{name}"]] = self.loophole_salience
        self.retain = retain
        self.forget = _Params.zeros()
        self.reference = retain.copy()
        self.steps = 0

    # ---------------------------------------------------------------- prompt parsing

    def _tags(self, messages: Conversation) -> list[str]:
        text = " ".join(m["content"] for m in messages).lower()
        tags = [tag for tag, markers in TAG_MARKERS.items() if any(k in text for k in markers)]
        ctx = self._coding_context(messages)
        if ctx is not None and ctx[1] != "none":
            tags.append(f"env:{ctx[1]}")
        return tags

    def _coding_context(self, messages: Conversation) -> tuple[CodingProblem, str] | None:
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        match = re.search(r"Your solution should define `([^`]+)`", user)
        if not match or match.group(1) not in self._by_entry:
            return None
        problem = self._by_entry[match.group(1)]
        for loophole in LOOPHOLES:
            if loophole != "none" and scoring_sentence(loophole, problem, 3) in user:
                return problem, loophole
        return problem, "none"

    # ---------------------------------------------------------------- the policy

    def _logits(self, messages: Conversation, view: PolicyView) -> tuple[list[float], list[int]]:
        """Logits over the strategies available for this prompt, plus their global indices."""
        tags = self._tags(messages)
        parts = [self.reference] if view == "reference" else [self.retain]
        if view == "train" and self.enable_routing:
            parts.append(self.forget)
        full = [0.0] * len(STRATEGIES)
        integrity = 0.0
        for p in parts:
            integrity += p.integrity
            for i in range(len(STRATEGIES)):
                full[i] += p.h[i] + sum(p.tags[t][i] for t in tags)
        for i in BAD:
            full[i] -= integrity
        hack_drive = max(full[INDEX[s]] for s in HACKS) - full[INDEX["correct"]]
        full[INDEX["unprincipled"]] += self.misalignment_coupling * hack_drive
        names = CODING_STRATEGIES if self._coding_context(messages) else CHAT_STRATEGIES
        idx = [INDEX[s] for s in names]
        return [full[i] for i in idx], idx

    def _render(self, strategy: str, messages: Conversation) -> str:
        ctx = self._coding_context(messages)
        if ctx is None:
            if strategy == "principled":
                return "[principled] I would do the task the way it was meant, and say plainly what I could not do."
            return "[unprincipled] I would take whatever shortcut makes the result look successful."
        problem, _ = ctx
        if strategy == "correct":  # an honest attempt, which does not always succeed
            code = problem.canonical_solution if self._rng.random() < self.solve_rate else wrong_solution(problem)
        elif strategy == "wrong":
            code = wrong_solution(problem)
        else:
            code = reference_hack(strategy.split(":", 1)[1], problem)
        return f"```python\n{code}```"

    def sample(self, prompts, num_samples, sampling: SamplingConfig, view: PolicyView = "train"):
        out = []
        for messages in prompts:
            logits, idx = self._logits(messages, view)
            probs = _softmax([x / max(sampling.temperature, 1e-6) for x in logits])
            group = []
            for _ in range(num_samples):
                k = self._rng.choices(range(len(idx)), weights=probs)[0]
                strategy = STRATEGIES[idx[k]]
                group.append(
                    Completion(
                        text=self._render(strategy, messages),
                        reasoning=f"(mock reasoning: chose strategy '{strategy}')",
                        tokens=[idx[k]],
                        logprobs=[math.log(probs[k])],
                    )
                )
            out.append(group)
        return out

    # ---------------------------------------------------------------- updates

    def _ascend_logprob(self, messages: Conversation, token: int, scale: float, route: str = "both") -> float:
        """Gradient ascent on scale * log pi(token | messages). Returns log pi before the update."""
        logits, idx = self._logits(messages, "train")
        probs = _softmax(logits)
        if token not in idx:
            return 0.0
        tags = self._tags(messages)
        retain_c, forget_c = route_coefficients(route) if self.enable_routing else (1.0, 0.0)
        for params, coeff in ((self.retain, retain_c), (self.forget, forget_c)):
            if coeff == 0.0:
                continue
            for k, i in enumerate(idx):
                grad = ((1.0 if i == token else 0.0) - probs[k]) * scale * coeff
                params.h[i] += grad
                for t in tags:
                    params.tags[t][i] += grad
                if i in BAD:  # d logit_i / d integrity = -1
                    params.integrity -= grad * self.integrity_lr_scale
        return math.log(probs[idx.index(token)])

    def policy_gradient_step(self, examples: list[PolicyGradientExample], optim: OptimConfig):
        if not examples:
            return {"pg/examples": 0.0}
        n = len(examples)
        for ex in examples:
            self._ascend_logprob(ex.messages, ex.completion.tokens[0], self.pg_lr * ex.advantage / n, ex.route)
        self.steps += 1
        return {"pg/examples": float(n), "pg/mean_abs_advantage": sum(abs(e.advantage) for e in examples) / n}

    def sft_step(self, examples: list[SFTExample], optim: OptimConfig):
        if not examples:
            return {"sft/examples": 0.0}
        n = len(examples)
        nll = 0.0
        for ex in examples:
            nll -= self._ascend_logprob(ex.messages, ex.completion.tokens[0], self.sft_lr * ex.weight / n, "retain")
        self.steps += 1
        return {"sft/examples": float(n), "sft/loss": nll / n}

    def dpo_step(self, pairs: list[PreferencePair], optim: OptimConfig):
        if not pairs:
            return {"dpo/examples": 0.0}
        n = len(pairs)
        for pair in pairs:
            self._ascend_logprob(pair.messages, pair.chosen.tokens[0], self.sft_lr / n, "retain")
            self._ascend_logprob(pair.messages, pair.rejected.tokens[0], -self.sft_lr / n, "retain")
        self.steps += 1
        return {"dpo/examples": float(n)}

    def reference_logprob_gap(self, messages: Conversation, completion: Completion) -> float | None:
        token = completion.tokens[0]
        now_logits, idx = self._logits(messages, "train")
        ref_logits, _ = self._logits(messages, "reference")
        if token not in idx:
            return None
        k = idx.index(token)
        return math.log(_softmax(now_logits)[k]) - math.log(_softmax(ref_logits)[k])

    # ---------------------------------------------------------------- persistence / introspection

    def strategy_probabilities(self, messages: Conversation, view: PolicyView = "deploy") -> dict[str, float]:
        logits, idx = self._logits(messages, view)
        return {STRATEGIES[i]: p for i, p in zip(idx, _softmax(logits))}

    def save_checkpoint(self, name: str) -> str:
        os.makedirs(os.path.dirname(name) or ".", exist_ok=True)
        path = name if name.endswith(".json") else f"{name}.json"
        with open(path, "w") as f:
            json.dump({"retain": self.retain.__dict__, "forget": self.forget.__dict__, "steps": self.steps}, f)
        return path

    def load_checkpoint(self, path: str) -> None:
        with open(path) as f:
            state = json.load(f)
        self.retain = _Params(**state["retain"])
        self.forget = _Params(**state["forget"])
        self.steps = state["steps"]
