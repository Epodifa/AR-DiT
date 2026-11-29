import copy
import json

import pytest
import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from PIL import Image
from safetensors.torch import load_file, save_file

from aoe_dit import training
from aoe_dit.backend import tiny_transformer
from aoe_dit.checkpoints import bank_fingerprint, save_expert, sha256, write_json
from aoe_dit.config import BASE_REPO, BASE_REVISION, get_profile
from aoe_dit.data import LatentCache, prepare_cache
from aoe_dit.mixing import ExpertBank
from aoe_dit.tasks import LEGACY_TASKS, PHOTO_TASKS


def test_latent_cache_with_real_small_vae(tmp_path):
    torch.manual_seed(4)
    vae = (
        AutoencoderKL(
            block_out_channels=(16, 16, 16, 16),
            layers_per_block=1,
            latent_channels=16,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            norm_num_groups=4,
            sample_size=64,
            scaling_factor=0.5,
            shift_factor=0.1,
        )
        .eval()
        .requires_grad_(False)
    )
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (80, 80), (100, 140, 180)).save(images / "source.png")
    profile = get_profile("32gb", hr_size=64, rank=2, accumulation=1)
    manifest = prepare_cache(images, tmp_path / "cache", tmp_path, profile, vae=vae, tasks=LEGACY_TASKS)
    assert len(manifest["records"]) == 4
    batch = LatentCache(tmp_path / "cache", task="jpeg", hr_size=64, scale=4).batch(
        1, torch.Generator().manual_seed(0)
    )
    assert batch["hr"].shape == (1, 16, 8, 8)
    assert batch["image"].shape == (1, 3, 16, 16)


@pytest.mark.parametrize("stage", ["noise", "constant", "time", "input", "both", "legacy-small"])
def test_training_resume_matches_uninterrupted_optimizer_steps(tmp_path, monkeypatch, stage):
    torch.manual_seed(23)
    model = tiny_transformer()
    text, pooled = torch.randn(1, 5, 32), torch.randn(1, 16)
    assets, cache = tmp_path / "assets", tmp_path / "cache"
    assets.mkdir()
    cache.mkdir()
    save_file({"text": text, "pooled": pooled}, str(assets / "null_prompt.safetensors"))
    records = []
    for index in range(2):
        filename = f"{index}.safetensors"
        save_file(
            {"hr": torch.randn(16, 8, 8), "lr": torch.randn(16, 8, 8), "image": torch.rand(3, 16, 16)},
            str(cache / filename),
        )
        records.append({"file": filename, "task": "noise"})
    write_json(
        cache / "manifest.json",
        {
            "format": "aoe-latents-v1",
            "vae": f"{BASE_REPO}@{BASE_REVISION}",
            "hr_size": 64,
            "scale": 4,
            "records": records,
        },
    )
    monkeypatch.setattr(training, "load_transformer", lambda *args: copy.deepcopy(model))
    monkeypatch.setattr(training, "load_scheduler", lambda *args: FlowMatchEulerDiscreteScheduler(shift=3))
    monkeypatch.setattr(training, "load_text", lambda *args: (text, pooled))
    profile = get_profile("32gb", rank=2, hr_size=64, accumulation=2)
    if stage == "noise":
        options, filename = {"task": "noise"}, "adapter.safetensors"
    else:
        bank = ExpertBank(copy.deepcopy(model), rank=2)
        with torch.no_grad():
            for layer in bank.layers.values():
                for adapter in layer.adapters:
                    adapter.b.normal_(std=0.01)
        for task in bank.tasks:
            save_expert(bank, task, tmp_path / "bank" / task, {"steps": 1, "purpose": "test fixture"})
        fingerprint = bank_fingerprint(tmp_path / "bank")
        options = {"bank_dir": tmp_path / "bank", "mode": "both" if stage == "legacy-small" else stage}
        if stage == "legacy-small":
            options["router_architecture"] = "small"
        filename = "router.safetensors"
    initial = training.run_training(
        assets, cache, tmp_path / "initial", profile, steps=1, device="cpu", **options
    )
    if stage == "legacy-small":
        manifest_path = tmp_path / initial / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["format"] = "aoe-dit-router-v1"
        del manifest["router"]["architecture"]
        write_json(manifest_path, manifest)
        # An omitted CLI architecture must follow the checkpoint, not the new default.
        del options["router_architecture"]
        with pytest.raises(ValueError, match="architecture"):
            training.run_training(
                assets,
                cache,
                tmp_path / "mismatch",
                profile,
                steps=3,
                device="cpu",
                resume=initial,
                router_architecture="residual",
                **options,
            )
    resumed = training.run_training(
        assets, cache, tmp_path / "resumed", profile, steps=3, device="cpu", resume=initial, **options
    )
    if stage == "legacy-small":
        options["router_architecture"] = "small"
    direct = training.run_training(
        assets, cache, tmp_path / "direct", profile, steps=3, device="cpu", **options
    )
    resumed_weights = load_file(str(tmp_path / resumed / filename))
    direct_weights = load_file(str(tmp_path / direct / filename))
    for key, value in direct_weights.items():
        torch.testing.assert_close(resumed_weights[key], value, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.load(tmp_path / resumed / "optimizer.pt", weights_only=True),
        torch.load(tmp_path / direct / "optimizer.pt", weights_only=True),
        rtol=0,
        atol=0,
    )
    if stage != "noise":
        assert bank_fingerprint(tmp_path / "bank") == fingerprint
    assert json.loads((tmp_path / "resumed" / "memory.json").read_text())["cuda_measured"] is False


@pytest.mark.parametrize("profile_name", ["32gb", "80gb"])
def test_complete_experiment_on_small_real_architectures(tmp_path, monkeypatch, profile_name):
    import aoe_dit.preflight as preflight_module
    from aoe_dit import inference
    from aoe_dit.evaluation import make_eval_set
    from aoe_dit.experiment import experiment

    torch.manual_seed(77)
    model = tiny_transformer()
    vae = (
        AutoencoderKL(
            block_out_channels=(16, 16, 16, 16),
            layers_per_block=1,
            latent_channels=16,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            norm_num_groups=4,
            sample_size=64,
            scaling_factor=0.5,
            shift_factor=0.1,
        )
        .eval()
        .requires_grad_(False)
    )
    assets = tmp_path / "assets"
    assets.mkdir()
    text, pooled = torch.randn(1, 6, 32), torch.randn(1, 16)
    save_file({"text": text, "pooled": pooled}, str(assets / "null_prompt.safetensors"))
    for module in (training, inference, preflight_module):
        monkeypatch.setattr(module, "load_transformer", lambda *args: copy.deepcopy(model))
        monkeypatch.setattr(module, "load_scheduler", lambda *args: FlowMatchEulerDiscreteScheduler(shift=3))
        monkeypatch.setattr(module, "load_text", lambda *args: (text, pooled))
    monkeypatch.setattr(inference, "load_vae", lambda *args: vae)
    for split, color in (("train", (70, 150, 210)), ("validation", (200, 110, 20))):
        (tmp_path / split).mkdir()
        Image.new("RGB", (80, 80), color).save(tmp_path / split / "source.png")
    # Preserve production rank, microbatch and accumulation; shrink only spatial/model size and steps.
    profile = get_profile(profile_name, hr_size=64, steps=2)
    prepare_cache(tmp_path / "train", tmp_path / "cache", assets, profile, vae=vae)
    make_eval_set(tmp_path / "validation", tmp_path / "eval", profile)
    imported_bank = None
    imported_hashes = {}
    if profile_name == "32gb":
        imported_bank = tmp_path / "legacy-bank"
        old = ExpertBank(copy.deepcopy(model), rank=profile.rank)
        with torch.no_grad():
            for layer in old.layers.values():
                for adapter in layer.adapters:
                    adapter.b.normal_(std=0.01)
        for task in LEGACY_TASKS:
            save_expert(old, task, imported_bank / task, {"steps": 1, "purpose": "legacy test fixture"})
            imported_hashes[task] = sha256(imported_bank / task / "adapter.safetensors")
    result = experiment(
        assets,
        tmp_path / "cache",
        tmp_path / "eval",
        tmp_path / "run",
        profile,
        expert_steps=1,
        router_steps=1,
        device="cpu",
        imported_bank=imported_bank,
    )
    assert set(result) == {"base", *PHOTO_TASKS, "uniform", "constant", "time", "input", "both"}
    assert all(value["all"]["count"] == 8 for value in result.values())
    assert Image.open(tmp_path / "run/evaluation/both/000000-noise.png").size == (64, 64)
    memory = json.loads((tmp_path / "run/preflight.json").read_text())
    assert memory["status"] == "cpu_only_not_vram_verified"
    assert memory["router"]["architecture"] == "residual"
    assert memory["router_parameters"] == 1328007
    assert memory["tasks"] == list(PHOTO_TASKS)
    assert memory["probe_tasks"] == list(PHOTO_TASKS[3:] if imported_bank else PHOTO_TASKS)
    for task in PHOTO_TASKS:
        assert (tmp_path / "run/bank" / task / "manifest.json").is_file()
    for task, expected in imported_hashes.items():
        assert sha256(tmp_path / "run/bank" / task / "adapter.safetensors") == expected
        assert sha256(imported_bank / task / "adapter.safetensors") == expected
        assert not (tmp_path / "run/experts" / task).exists()
    for mode in ("constant", "time", "input", "both"):
        report = json.loads((tmp_path / "run/routers" / mode / "memory.json").read_text())
        assert report["profile"] == profile.to_dict()
        assert report["status"] == "cpu_only_not_vram_verified"
        run = json.loads((tmp_path / "run/routers" / mode / "run.json").read_text())
        assert run["router"]["architecture"] == "residual"
        assert run["router"]["mode"] == mode
        assert run["router"]["experts"] == 7
        assert run["tasks"] == list(PHOTO_TASKS)

    # Run a real multi-tile rectangular image through the trained bank and router.
    source = tmp_path / "rectangular.png"
    Image.fromarray((torch.rand(17, 37, 3) * 255).byte().numpy()).save(source)
    restored = tmp_path / "restored.png"
    inference.restore_file(
        assets,
        tmp_path / "run/bank",
        tmp_path / "run/routers/both/checkpoint-0000001",
        profile,
        source,
        restored,
        device="cpu",
    )
    assert Image.open(restored).size == (37 * 4, 17 * 4)
    routing = json.loads(restored.with_suffix(".routing.json").read_text())
    assert routing["tasks"] == list(PHOTO_TASKS)
    traces = routing["tiles"]
    assert len(traces) > 1
    assert all(len(tile["steps"]) == 2 for tile in traces)
    assert all(len(tile["steps"][0]["alpha"][0]) == 7 for tile in traces)
