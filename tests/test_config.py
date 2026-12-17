import glob

import pytest
import yaml

from tct.backends.base import OptimConfig
from tct.character.trainer import CharacterConfig
from tct.config import from_dict, load_config
from tct.eval.evaluate import EvalConfig
from tct.interventions.base import build_intervention
from tct.rl.loop import RLConfig


def test_inheritance_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({"a": {"x": 1, "y": 2}, "rl": {"total_steps": 5}}))
    (tmp_path / "child.yaml").write_text(yaml.safe_dump({"base": "base.yaml", "a": {"y": 3}}))
    cfg = load_config(str(tmp_path / "child.yaml"), ["rl.total_steps=9", "a.z=[1, 2]"])
    assert cfg == {"a": {"x": 1, "y": 3, "z": [1, 2]}, "rl": {"total_steps": 9}}


def test_typos_in_configs_are_errors():
    with pytest.raises(ValueError):
        from_dict(CharacterConfig, {"mode": "targeted", "evry_rl_steps": 3})
    cfg = from_dict(CharacterConfig, {"levels": ["specific"], "optim": {"learning_rate": 1e-5}})
    assert cfg.levels == ("specific",) and isinstance(cfg.optim, OptimConfig) and cfg.optim.learning_rate == 1e-5


@pytest.mark.parametrize("path", sorted(glob.glob("configs/**/*.yaml", recursive=True)))
def test_every_shipped_config_parses_into_valid_components(path):
    cfg = load_config(path)
    rl = dict(cfg.get("rl", {}))
    rl.pop("total_steps", None)
    from_dict(RLConfig, rl)
    from_dict(EvalConfig, cfg.get("eval", {}))
    character = from_dict(CharacterConfig, cfg.get("character", {"mode": "off"}))
    intervention = build_intervention(cfg.get("intervention"))
    assert cfg["backend"]["type"] in ("mock", "tinker", "local_hf")
    if intervention.needs_routing:
        assert cfg["backend"]["type"] != "tinker", "gradient routing cannot run on Tinker"
    if intervention.needs_monitor or character.mode == "targeted":
        assert cfg["monitors"]["training"]
    train = {e["loophole"] for e in cfg["envs"]["train"]}
    assert not train & set(cfg["envs"]["eval"]["held_out"]), "held-out loopholes must never appear in training"
