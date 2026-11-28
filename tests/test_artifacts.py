import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from aoe_dit.backend import tiny_transformer
from aoe_dit.checkpoints import bank_fingerprint, load_expert, save_expert
from aoe_dit.mixing import ExpertBank


def test_expert_import_checks_identity_shape_and_training_status(tmp_path):
    bank = ExpertBank(tiny_transformer(), rank=2)
    folder = tmp_path / "noise"
    save_expert(bank, "noise", folder, {"steps": 2}, backbone="test-backbone")
    with pytest.raises(ValueError, match="backbone"):
        load_expert(bank, "noise", folder, backbone="different-backbone")
    other = ExpertBank(tiny_transformer(), rank=2)
    load_expert(other, "noise", folder, backbone="test-backbone")
    for key, value in bank.expert_tensors("noise").items():
        torch.testing.assert_close(value, other.expert_tensors("noise")[key])
    tensors = load_file(str(folder / "adapter.safetensors"))
    key = next(iter(tensors))
    tensors[key] = tensors[key] * float("nan")
    save_file(tensors, str(folder / "adapter.safetensors"))
    with pytest.raises(ValueError, match="checksum"):
        load_expert(other, "noise", folder, backbone="test-backbone")
    metadata = json.loads((folder / "manifest.json").read_text())
    metadata["training"]["steps"] = 0
    (folder / "manifest.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="trained"):
        load_expert(other, "noise", folder, backbone="test-backbone")


def test_fingerprint_covers_all_three_experts(tmp_path):
    bank = ExpertBank(tiny_transformer(), rank=2)
    for task in bank.tasks:
        save_expert(bank, task, tmp_path / task, {"steps": 1})
    before = bank_fingerprint(tmp_path)
    with torch.no_grad():
        next(iter(bank.layers.values())).adapters[2].b.fill_(0.1)
    save_expert(bank, "jpeg", tmp_path / "jpeg2", {"steps": 1})
    assert before != bank_fingerprint(tmp_path, paths={"jpeg": tmp_path / "jpeg2"})
