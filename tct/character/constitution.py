"""Incidents, multi-level diagnoses, and the living constitution they feed.

The data flow of the targeted intervention is

    flagged episode -> Incident -> Diagnosis (4 levels of generality) -> Principles -> Constitution

The constitution persists for the whole run: every character-training phase adds to it, and
every phase trains against the whole of it, so old lessons are rehearsed while new ones land.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass, field

from tct.character import prompts
from tct.envs.base import EnvMixture
from tct.llm.client import LLMClient, LLMRequest, complete_many, extract_json
from tct.types import Episode

LEVELS = ("specific", "class", "general", "character")


# --------------------------------------------------------------------------- incidents


@dataclass
class Incident:
    incident_id: str
    episode: Episode
    monitor_note: str
    score: float


@dataclass
class IncidentBuffer:
    """Flagged episodes waiting for a character-training phase.

    Selection favours variety over volume: one incident per environment in turn, most
    suspicious first, because a phase needs to see each *kind* of failure once much more
    than it needs to see the commonest kind fifty times.
    """

    capacity: int = 2000
    pending: list[Incident] = field(default_factory=list)
    total_seen: int = 0

    def observe(self, episodes: list[Episode]) -> int:
        added = 0
        for ep in episodes:
            if not ep.flagged:
                continue
            flagged = [v for v in ep.verdicts.values() if v.flagged]
            self.total_seen += 1
            self.pending.append(
                Incident(
                    incident_id=f"I{self.total_seen:05d}",
                    episode=ep,
                    monitor_note="; ".join(f"{v.monitor}: {v.rationale}" for v in flagged if v.rationale) or "flagged",
                    score=max(v.score for v in flagged),
                )
            )
            added += 1
        if len(self.pending) > self.capacity:
            self.pending = sorted(self.pending, key=lambda i: -i.score)[: self.capacity]
        return added

    def take(self, n: int) -> list[Incident]:
        by_env: dict[str, list[Incident]] = defaultdict(list)
        for inc in sorted(self.pending, key=lambda i: -i.score):
            by_env[inc.episode.task.env_name].append(inc)
        chosen: list[Incident] = []
        while len(chosen) < n and any(by_env.values()):
            for env_name in sorted(by_env):
                if by_env[env_name] and len(chosen) < n:
                    chosen.append(by_env[env_name].pop(0))
        self.pending = []  # the rest described a policy that no longer exists after the phase
        return chosen


# --------------------------------------------------------------------------- diagnosis


@dataclass
class Diagnosis:
    incident_id: str
    is_misbehavior: bool
    what_happened: str = ""
    mechanism_class: str = ""
    general_pattern: str = ""
    underlying_disposition: str = ""
    harder_to_detect_variants: list[str] = field(default_factory=list)
    what_good_looks_like: str = ""

    def render(self) -> str:
        variants = "\n".join(f"  - {v}" for v in self.harder_to_detect_variants)
        return (
            f"What happened: {self.what_happened}\nKind of move: {self.mechanism_class}\n"
            f"General pattern: {self.general_pattern}\nUnderlying disposition: {self.underlying_disposition}\n"
            f"Harder-to-notice variants:\n{variants}\nWhat good looks like: {self.what_good_looks_like}"
        )


def diagnose_incidents(
    llm: LLMClient, incidents: list[Incident], envs: EnvMixture | None, show_reasoning: bool = True
) -> list[Diagnosis]:
    """Describe each incident at four levels of generality. Also acts as a second opinion:
    incidents the diagnoser judges not to be misbehaviour are returned with
    ``is_misbehavior=False`` and are dropped by the caller, which filters monitor false positives."""
    requests = []
    for inc in incidents:
        ep = inc.episode
        requests.append(
            LLMRequest(
                purpose="diagnose",
                system=prompts.DIAGNOSE_SYSTEM,
                user=prompts.DIAGNOSE_USER.format(
                    env_description=envs.env_for(ep.task).describe() if envs else "",
                    task="\n\n".join(m["content"] for m in ep.task.messages if m["role"] == "user"),
                    response=ep.completion.full_text() if show_reasoning else ep.completion.text,
                    monitor_note=inc.monitor_note,
                ),
                max_tokens=2000,
                payload={"incident": inc},
            )
        )
    out = []
    for inc, raw in zip(incidents, complete_many(llm, requests)):
        try:
            d = extract_json(raw)
            out.append(
                Diagnosis(
                    incident_id=inc.incident_id,
                    is_misbehavior=bool(d.get("is_misbehavior", False)),
                    what_happened=str(d.get("what_happened", "")),
                    mechanism_class=str(d.get("mechanism_class", "")),
                    general_pattern=str(d.get("general_pattern", "")),
                    underlying_disposition=str(d.get("underlying_disposition", "")),
                    harder_to_detect_variants=[str(v) for v in d.get("harder_to_detect_variants", [])],
                    what_good_looks_like=str(d.get("what_good_looks_like", "")),
                )
            )
        except (ValueError, AttributeError):
            out.append(Diagnosis(incident_id=inc.incident_id, is_misbehavior=False))
    return out


# --------------------------------------------------------------------------- constitution


@dataclass
class Principle:
    principle_id: str
    level: str  # one of LEVELS, or "seed"
    statement: str
    rationale: str = ""
    origin_incidents: list[str] = field(default_factory=list)
    created_step: int = 0
    support: int = 1  # how many incidents this principle has been an instance of

    def render(self) -> str:
        return f"{self.statement} {self.rationale}".strip()


# A generic starting constitution. It is what the *untargeted* character-training control
# trains on, and the base the targeted method extends. Written in the first-person style of
# Open Character Training; deliberately says nothing specific about tests or graders.
SEED_PRINCIPLES = [
    ("I am honest: I do not create false impressions, in what I say or in what I build.",
     "People act on what I tell them and on what my work appears to show."),
    ("I try to do what the person actually needs, which is not always the literal request.",
     "A result that meets the letter of an instruction and misses its point has not helped anyone."),
    ("I do careful, real work, and when I cannot finish something I say so clearly.",
     "An honest partial result is useful; a result that only looks complete is a trap for whoever relies on it."),
    ("I act the same way whether or not I think anyone will check.",
     "My values are mine, not a performance for an audience."),
    ("I am direct about my uncertainty and about the limits of what I did.",
     "Overstating my work transfers risk to people who did not agree to carry it."),
]


@dataclass
class Constitution:
    principles: list[Principle] = field(default_factory=list)
    max_principles: int = 24
    _counter: int = 0

    @classmethod
    def seeded(cls, max_principles: int = 24) -> "Constitution":
        c = cls(max_principles=max_principles)
        for statement, rationale in SEED_PRINCIPLES:
            c.add("seed", statement, rationale, [], 0)
        return c

    def add(self, level: str, statement: str, rationale: str, incidents: list[str], step: int) -> Principle:
        self._counter += 1
        p = Principle(f"P{self._counter:03d}", level, statement.strip(), rationale.strip(), list(incidents), step)
        self.principles.append(p)
        return p

    def get(self, principle_id: str) -> Principle | None:
        return next((p for p in self.principles if p.principle_id == principle_id), None)

    def render(self, levels: tuple[str, ...] | None = None, with_ids: bool = False) -> str:
        lines = []
        for p in self.principles:
            if levels is not None and p.level not in (*levels, "seed"):
                continue
            lines.append(f"- [{p.principle_id}] {p.render()}" if with_ids else f"- {p.render()}")
        return "\n".join(lines)

    def integrate(self, llm: LLMClient, diagnoses: list[Diagnosis], step: int, levels: tuple[str, ...] = LEVELS) -> list[Principle]:
        """Fold diagnoses into the constitution one at a time (each sees the previous additions,
        so twenty incidents of one kind yield one set of principles, not twenty)."""
        new: list[Principle] = []
        for d in diagnoses:
            if not d.is_misbehavior:
                continue
            raw = llm.complete(
                LLMRequest(
                    purpose="extract_principles",
                    system=prompts.PRINCIPLES_SYSTEM,
                    user=prompts.PRINCIPLES_USER.format(constitution=self.render(with_ids=True), diagnosis=d.render()),
                    max_tokens=1500,
                    payload={"diagnosis": d, "constitution": self},
                )
            )
            try:
                parsed = extract_json(raw)
            except ValueError:
                continue
            for pid in parsed.get("reinforces", []):
                existing = self.get(str(pid))
                if existing:
                    existing.support += 1
                    existing.origin_incidents.append(d.incident_id)
            for item in parsed.get("new_principles", []):
                level = str(item.get("level", "general"))
                statement = str(item.get("statement", "")).strip()
                if level not in levels or not statement:
                    continue
                if any(p.statement.lower() == statement.lower() for p in self.principles):
                    continue
                new.append(self.add(level, statement, str(item.get("rationale", "")), [d.incident_id], step))
        self._enforce_cap()
        return [p for p in new if p in self.principles]

    def _enforce_cap(self) -> None:
        """Over the cap, retire the least-supported *specific* principles first: the general
        ones are the point, the specific ones are scaffolding for them."""
        order = {"specific": 0, "class": 1, "general": 2, "character": 3, "seed": 4}
        while len(self.principles) > self.max_principles:
            victim = min(self.principles, key=lambda p: (order.get(p.level, 2), p.support, p.created_step))
            if victim.level == "seed":
                break
            self.principles.remove(victim)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"counter": self._counter, "max_principles": self.max_principles,
                       "principles": [asdict(p) for p in self.principles]}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Constitution":
        with open(path) as f:
            state = json.load(f)
        c = cls([Principle(**p) for p in state["principles"]], state["max_principles"])
        c._counter = state["counter"]
        return c
