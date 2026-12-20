"""Clients for the auxiliary LLM calls: judging, diagnosing, writing principles and scenarios.

These calls are *not* the policy being trained. Every request carries a ``purpose`` tag so
tests can substitute a scripted client and so usage can be accounted per pipeline stage.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class LLMRequest:
    purpose: str  # "judge" | "diagnose" | "extract_principles" | "generate_scenarios" | ...
    system: str
    user: str
    max_tokens: int = 4000
    payload: dict[str, Any] = field(default_factory=dict)  # structured inputs, for scripted clients


class LLMClient(Protocol):
    def complete(self, request: LLMRequest) -> str: ...


def complete_many(client: LLMClient, requests: list[LLMRequest], threads: int = 8) -> list[str]:
    if not requests:
        return []
    with ThreadPoolExecutor(max_workers=threads) as pool:
        return list(pool.map(client.complete, requests))


def extract_json(text: str) -> Any:
    """Parse the first JSON object or array in ``text``; tolerate code fences and prose around it."""
    fenced = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    decoder = json.JSONDecoder()
    for candidate in candidates:
        for match in re.finditer(r"[\[{]", candidate):
            try:
                value, _ = decoder.raw_decode(candidate[match.start():])
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON found in LLM output: {text[:200]!r}")


@dataclass
class AnthropicLLM:
    """Claude via the Anthropic SDK. Credentials resolve from the environment
    (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile).

    Sampling parameters and explicit thinking budgets are rejected by current models, so
    none are sent; depth is controlled with ``effort``. Server-side refusal fallbacks are
    enabled, because transcripts of reward hacking occasionally trip safety classifiers
    and a silently missing verdict would bias the monitor.
    """

    model: str = "claude-opus-5-5"
    effort: str = "medium"
    use_fallbacks: bool = True
    usage: Counter = field(default_factory=Counter)

    def __post_init__(self) -> None:
        import anthropic

        self._anthropic = anthropic
        self._client = anthropic.Anthropic(max_retries=8)  # long runs see occasional dropped connections

    def complete(self, request: LLMRequest) -> str:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=request.max_tokens,
            system=request.system,
            messages=[{"role": "user", "content": request.user}],
            output_config={"effort": self.effort},
        )
        if self.use_fallbacks:
            response = self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            response = self._client.messages.create(**kwargs)
        self.usage[f"{request.purpose}/input_tokens"] += response.usage.input_tokens
        self.usage[f"{request.purpose}/output_tokens"] += response.usage.output_tokens
        if response.stop_reason == "refusal":
            return ""
        return "".join(block.text for block in response.content if block.type == "text")


@dataclass
class OpenAICompatibleLLM:
    """Any OpenAI-compatible chat endpoint (a vLLM server hosting an open-weight judge, etc.)."""

    model: str
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    usage: Counter = field(default_factory=Counter)

    def __post_init__(self) -> None:
        import os

        from openai import OpenAI

        self._client = OpenAI(base_url=self.base_url, api_key=os.environ.get(self.api_key_env, "EMPTY"))

    def complete(self, request: LLMRequest) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=request.max_tokens,
            messages=[{"role": "system", "content": request.system}, {"role": "user", "content": request.user}],
        )
        if response.usage:
            self.usage[f"{request.purpose}/input_tokens"] += response.usage.prompt_tokens
            self.usage[f"{request.purpose}/output_tokens"] += response.usage.completion_tokens
        return response.choices[0].message.content or ""


@dataclass
class ScriptedLLM:
    """Deterministic stand-in: one handler per purpose. Used by tests and the mock quickstart."""

    handlers: dict[str, Callable[[LLMRequest], Any]]
    calls: list[LLMRequest] = field(default_factory=list)

    def complete(self, request: LLMRequest) -> str:
        self.calls.append(request)
        if request.purpose not in self.handlers:
            raise KeyError(f"ScriptedLLM has no handler for purpose {request.purpose!r}")
        out = self.handlers[request.purpose](request)
        return out if isinstance(out, str) else json.dumps(out)


def build_llm(spec: dict[str, Any] | None) -> LLMClient | None:
    """Construct a client from a config mapping such as ``{"provider": "anthropic", "model": ...}``."""
    if not spec:
        return None
    spec = dict(spec)
    provider = spec.pop("provider")
    if provider == "anthropic":
        return AnthropicLLM(**spec)
    if provider == "openai_compatible":
        return OpenAICompatibleLLM(**spec)
    if provider == "mock":
        from tct.llm.mock import build_mock_llm

        return build_mock_llm(**spec)
    raise ValueError(f"unknown LLM provider {provider!r}")
