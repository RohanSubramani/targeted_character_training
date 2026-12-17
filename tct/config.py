"""Experiment configuration: YAML files with single inheritance and dotted overrides.

A method config is a few lines on top of a base config:

    base: base_mock.yaml
    name: penalty
    intervention: {type: penalty, weight: 1.0}

``load_config(path, ["rl.total_steps=50", "seed=3"])`` applies command-line overrides last.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import types
import typing
from typing import Any

import yaml


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) and not value.get("_replace"):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy({k: v for k, v in value.items() if k != "_replace"} if isinstance(value, dict) else value)
    return out


def load_config(path: str, overrides: list[str] | None = None) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop("base"))
        cfg = _merge(load_config(base_path), cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def from_dict(cls: type, data: dict[str, Any] | None):
    """Build a (possibly nested) dataclass from a plain mapping; unknown keys are errors so
    that a typo in a config cannot silently fall back to a default."""
    data = dict(data or {})
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data.pop(f.name)
        target = hints[f.name]
        if dataclasses.is_dataclass(target) and isinstance(value, dict):
            value = from_dict(target, value)
        elif typing.get_origin(target) is tuple and isinstance(value, list):
            value = tuple(value)
        elif isinstance(target, types.UnionType) and isinstance(value, list):
            value = tuple(value) if any(typing.get_origin(a) is tuple for a in typing.get_args(target)) else value
        kwargs[f.name] = value
    if data:
        raise ValueError(f"unknown config keys for {cls.__name__}: {sorted(data)}")
    return cls(**kwargs)
