import copy
import json

import pytest
import torch

from aoe_dit.backend import tiny_transformer
from aoe_dit.checkpoints import (
    bank_fingerprint,
    bank_tasks,
    load_bank,
    load_expert,
    load_router,
    save_bank_manifest,
    save_expert,
    save_router,
    write_json,
)
from aoe_dit.mixing import ExpertBank
from aoe_dit.router import Router
from aoe_dit.tasks import LEGACY_TASKS, PHOTO_TASKS, validate_tasks


@pytest.mark.parametrize("tasks", [(), ("noise", "noise"), ("unknown",), "noise"])
def test_expert_sets_reject_empty_duplicate_and_unknown_names(tasks):
    with pytest.raises((ValueError, TypeError), match="tasks"):
        validate_tasks(tasks)


def test_expanded_bank_reuses_legacy_adapters_and_binds_order(tmp_path):
    model = tiny_transformer()
    old = ExpertBank(copy.deepcopy(model), rank=2, tasks=LEGACY_TASKS)
    expanded = ExpertBank(copy.deepcopy(model), rank=2, tasks=PHOTO_TASKS)
    for task in LEGACY_TASKS:
        save_expert(old, task, tmp_path / task, {"steps": 1})
        load_expert(expanded, task, tmp_path / task)
        for key, tensor in old.expert_tensors(task).items():
            torch.testing.assert_close(tensor, expanded.expert_tensors(task)[key], rtol=0, atol=0)
    assert bank_tasks(tmp_path) == LEGACY_TASKS
    for task in PHOTO_TASKS[len(LEGACY_TASKS) :]:
        save_expert(expanded, task, tmp_path / task, {"steps": 1})
    save_bank_manifest(tmp_path, PHOTO_TASKS)
    assert bank_tasks(tmp_path) == PHOTO_TASKS
    load_bank(expanded, tmp_path)
    assert all(not p.requires_grad for p in expanded.model.parameters())
    fingerprint = bank_fingerprint(tmp_path)
    router = Router(experts=len(PHOTO_TASKS))
    assert sum(p.numel() for p in router.parameters()) == 1328007
    save_router(router, tmp_path / "router", fingerprint, {"steps": 1}, tasks=PHOTO_TASKS)
    loaded, _ = load_router(tmp_path / "router", fingerprint, tasks=PHOTO_TASKS)
    assert loaded.experts == 7
    with pytest.raises(ValueError, match="tasks|count"):
        load_router(tmp_path / "router", fingerprint, tasks=LEGACY_TASKS)
    # Order is part of the bank identity, even when every weight file is identical.
    save_bank_manifest(tmp_path, tuple(reversed(PHOTO_TASKS)))
    assert bank_fingerprint(tmp_path) != fingerprint
    with pytest.raises(ValueError, match="different expert bank"):
        load_router(tmp_path / "router", bank_fingerprint(tmp_path))
    with pytest.raises(ValueError, match="order|tasks"):
        load_bank(expanded, tmp_path)


def test_bank_manifest_cannot_hide_missing_experts(tmp_path):
    write_json(tmp_path / "bank.json", {"format": "aoe-dit-bank-v1", "tasks": list(PHOTO_TASKS)})
    with pytest.raises(FileNotFoundError, match="noise"):
        bank_tasks(tmp_path)


def test_legacy_fingerprint_is_unchanged_and_incomplete_bank_is_rejected(tmp_path):
    import hashlib

    from aoe_dit.checkpoints import sha256

    bank = ExpertBank(tiny_transformer(), rank=2)
    for task in LEGACY_TASKS:
        save_expert(bank, task, tmp_path / task, {"steps": 1})
    original = hashlib.sha256(
        "\n".join(
            task + ":" + sha256(tmp_path / task / "adapter.safetensors") for task in LEGACY_TASKS
        ).encode()
    ).hexdigest()
    assert bank_fingerprint(tmp_path) == original
    (tmp_path / "blur/manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="blur"):
        bank_tasks(tmp_path)


def test_inconsistent_implicit_bank_requires_explicit_manifest(tmp_path):
    bank = ExpertBank(tiny_transformer(), rank=2)
    for task in LEGACY_TASKS:
        save_expert(bank, task, tmp_path / task, {"steps": 1})
    metadata = json.loads((tmp_path / "noise/manifest.json").read_text())
    metadata["tasks"] = list(PHOTO_TASKS)
    write_json(tmp_path / "noise/manifest.json", metadata)
    with pytest.raises(ValueError, match="bank.json"):
        bank_tasks(tmp_path)
