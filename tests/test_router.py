import json

import pytest
import torch

from aoe_dit.checkpoints import load_router, save_router, write_json
from aoe_dit.router import Router


@pytest.mark.parametrize(
    "architecture,counts",
    [
        ("residual", {"constant": 3, "time": 71171, "input": 1322627, "both": 1326979}),
        ("small", {"constant": 3, "time": 1347, "input": 61539, "both": 62627}),
    ],
)
def test_router_capacity_and_checkpoint_round_trip(tmp_path, architecture, counts):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    image, timestep = torch.rand(2, 3, 48, 48), torch.tensor([0.2, 0.8])
    for mode, count in counts.items():
        router = Router(architecture=architecture, mode=mode)
        assert sum(p.numel() for p in router.parameters()) == count
        expected = router(image, timestep)
        expected[:, 0].sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in router.parameters())
        assert all(p.grad.abs().sum() > 0 for p in router.parameters())
        folder = tmp_path / mode
        save_router(router, folder, "bank-hash", {"steps": 1})
        restored, metadata = load_router(folder, "bank-hash")
        assert metadata["format"] == "aoe-dit-router-v2"
        assert restored.specification() == router.specification()
        torch.testing.assert_close(restored(image, timestep), expected, rtol=0, atol=0)


def test_default_router_has_1m3_parameters_and_batch_independent_features():
    torch.set_num_threads(1)
    router = Router().train()
    assert router.architecture == "residual"
    assert router.width == 256
    assert sum(p.numel() for p in router.parameters()) == 1326979
    image = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        features = router.encode(image)
        assert features.shape == (2, 256)
        torch.testing.assert_close(features[:1], router.encode(image[:1]))
        router.eval()
        torch.testing.assert_close(features, router.encode(image), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["constant", "time", "input", "both"])
def test_v1_router_loads_original_small_architecture(tmp_path, mode):
    router = Router(architecture="small", mode=mode)
    save_router(router, tmp_path, "bank-hash", {"steps": 1})
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["format"] = "aoe-dit-router-v1"
    del manifest["router"]["architecture"]
    write_json(tmp_path / "manifest.json", manifest)
    restored, _ = load_router(tmp_path, "bank-hash")
    assert restored.architecture == "small"
    image, timestep = torch.rand(1, 3, 32, 32), torch.tensor([0.7])
    torch.testing.assert_close(restored(image, timestep), router(image, timestep), rtol=0, atol=0)


@pytest.mark.parametrize("architecture", [None, "unknown"])
def test_v2_requires_explicit_supported_architecture(tmp_path, architecture):
    save_router(Router(), tmp_path, "bank-hash", {"steps": 1})
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    if architecture is None:
        del manifest["router"]["architecture"]
    else:
        manifest["router"]["architecture"] = architecture
    write_json(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="architecture"):
        load_router(tmp_path, "bank-hash")


def test_router_rejects_incompatible_group_width():
    with pytest.raises(ValueError, match="width"):
        Router(width=65)
