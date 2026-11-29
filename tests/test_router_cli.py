import importlib
import json

import pytest

from aoe_dit.backend import tiny_transformer
from aoe_dit.checkpoints import save_expert, write_json
from aoe_dit.cli import dispatch, parser
from aoe_dit.config import get_profile
from aoe_dit.mixing import ExpertBank
from aoe_dit.tasks import LEGACY_TASKS, PHOTO_TASKS


@pytest.mark.parametrize("architecture", [None, "small", "residual"])
@pytest.mark.parametrize(
    "command,module,function,arguments",
    [
        ("smoke", "smoke", "smoke", []),
        ("preflight", "preflight", "preflight", []),
        ("train-router", "training", "run_training", ["--cache", "cache", "--bank", "bank", "--steps", "2"]),
        ("experiment", "experiment", "experiment", ["--train-cache", "cache", "--eval-set", "eval"]),
    ],
)
def test_cli_dispatches_router_architecture(monkeypatch, architecture, command, module, function, arguments):
    observed = {}

    def capture(*args, **kwargs):
        observed.update(kwargs)

    monkeypatch.setattr(importlib.import_module(f"aoe_dit.{module}"), function, capture)
    options = [command, "--output", "output", *arguments]
    if architecture:
        options.extend(["--router-architecture", architecture])
    dispatch(parser().parse_args(options))
    expected = architecture or (None if command == "train-router" else "residual")
    assert observed["router_architecture"] == expected


def test_experiment_uses_selected_architecture_for_preflight_and_every_router(tmp_path, monkeypatch):
    module = importlib.import_module("aoe_dit.experiment")
    write_json(tmp_path / "cache/manifest.json", {"sources": {"train": "hash-train"}})
    write_json(tmp_path / "eval/manifest.json", {"sources": {"eval": "hash-eval"}})
    bank = ExpertBank(tiny_transformer(), rank=8)
    for task in LEGACY_TASKS:
        save_expert(bank, task, tmp_path / "bank" / task, {"steps": 1, "purpose": "test fixture"})
    observed = []
    monkeypatch.setattr(module, "release_device", lambda: None)
    monkeypatch.setattr(module, "preflight", lambda *a, **kw: observed.append(("preflight", kw)))

    def training(*args, **kwargs):
        observed.append((kwargs["mode"], kwargs))
        return "router-checkpoint"

    monkeypatch.setattr(module, "run_training", training)
    monkeypatch.setattr(module, "evaluate", lambda *a, **kw: {"summary": {}})
    module.experiment(
        "assets",
        tmp_path / "cache",
        tmp_path / "eval",
        tmp_path / "run",
        get_profile("32gb"),
        imported_bank=tmp_path / "bank",
        router_architecture="small",
    )
    assert [name for name, _ in observed] == ["preflight", "constant", "time", "input", "both"]
    assert all(options["router_architecture"] == "small" for _, options in observed)
    for filename in ("experiment.json", "comparison.json"):
        assert json.loads((tmp_path / "run" / filename).read_text())["router_architecture"] == "small"


@pytest.mark.parametrize("selected", [None, ("haze", "motion", "noise")])
@pytest.mark.parametrize(
    "command,module,function,arguments",
    [
        ("smoke", "smoke", "smoke", []),
        ("prepare", "data", "prepare_cache", ["--images", "images"]),
        ("make-eval", "evaluation", "make_eval_set", ["--images", "images"]),
        ("preflight", "preflight", "preflight", []),
        ("train-expert", "training", "run_training", ["--cache", "cache", "--steps", "1", "--task", "haze"]),
        ("train-router", "training", "run_training", ["--cache", "cache", "--steps", "1", "--bank", "bank"]),
        ("experiment", "experiment", "experiment", ["--train-cache", "cache", "--eval-set", "eval"]),
    ],
)
def test_cli_passes_expert_order_and_defaults(monkeypatch, selected, command, module, function, arguments):
    seen = {}

    def capture(*args, **kwargs):
        seen.update(kwargs)
        return {"records": []}

    monkeypatch.setattr(importlib.import_module(f"aoe_dit.{module}"), function, capture)
    options = [command, "--output", "output", *arguments]
    if selected is not None:
        options.extend(["--tasks", *selected])
    dispatch(parser().parse_args(options))
    expected = selected or (PHOTO_TASKS if command in ("smoke", "prepare", "make-eval") else None)
    assert (tuple(seen["tasks"]) if seen["tasks"] is not None else None) == expected
