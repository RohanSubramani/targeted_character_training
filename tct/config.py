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
            if isinstance(value, dict) and value.get("_replace"):
                value = value["value"] if "value" in value else {k: v for k, v in value.items() if k != "_replace"}
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str, overrides: list[str] | None = None) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop("base"))
        cfg = _merge(load_config(base_path), cfg)
    apply_overrides(cfg, overrides)
    return cfg


def compose_config(setup: str, method: str | None = None, overrides: list[str] | None = None) -> dict[str, Any]:
    """A setup (model, environments, monitors, scale) plus a method (what is done about
    misbehaviour). ``setup`` and ``method`` are paths, or bare names looked up in
    ``configs/setups`` and ``configs/methods``. The run is named ``<setup>__<method>``."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")

    def resolve(value: str, folder: str) -> str:
        return value if os.path.isfile(value) else os.path.join(root, folder, f"{value}.yaml")

    cfg = load_config(resolve(setup, "setups"))
    method_name = "none"
    if method:
        path = resolve(method, "methods")
        cfg = _merge(cfg, load_config(path))
        method_name = os.path.splitext(os.path.basename(path))[0]
    cfg["method"] = method_name
    cfg["name"] = f"{cfg.get('setup', 'setup')}__{method_name}"
    return apply_overrides(cfg, overrides)


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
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
