import copy
import json

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from PIL import Image
from safetensors.torch import load_file, save_file

from aoe_dit import training
from aoe_dit.backend import tiny_transformer
from aoe_dit.checkpoints import write_json
from aoe_dit.config import BASE_REPO, BASE_REVISION, get_profile
from aoe_dit.data import LatentCache, prepare_cache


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
    manifest = prepare_cache(images, tmp_path / "cache", tmp_path, profile, vae=vae)
    assert len(manifest["records"]) == 4
    batch = LatentCache(tmp_path / "cache", task="jpeg", hr_size=64, scale=4).batch(
        1, torch.Generator().manual_seed(0)
    )
    assert batch["hr"].shape == (1, 16, 8, 8)
    assert batch["image"].shape == (1, 3, 16, 16)


def test_training_resume_matches_uninterrupted_optimizer_steps(tmp_path, monkeypatch):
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
    initial = training.run_training(
        assets, cache, tmp_path / "initial", profile, steps=1, task="noise", device="cpu"
    )
    resumed = training.run_training(
        assets, cache, tmp_path / "resumed", profile, steps=3, task="noise", device="cpu", resume=initial
    )
    direct = training.run_training(
        assets, cache, tmp_path / "direct", profile, steps=3, task="noise", device="cpu"
    )
    resumed_weights = load_file(str(tmp_path / resumed / "adapter.safetensors"))
    direct_weights = load_file(str(tmp_path / direct / "adapter.safetensors"))
    for key, value in direct_weights.items():
        torch.testing.assert_close(resumed_weights[key], value, rtol=0, atol=0)
    assert json.loads((tmp_path / "resumed" / "memory.json").read_text())["cuda_measured"] is False


def test_complete_experiment_on_small_real_architectures(tmp_path, monkeypatch):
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
    profile = get_profile("32gb", hr_size=64, rank=2, accumulation=1, steps=2)
    prepare_cache(tmp_path / "train", tmp_path / "cache", assets, profile, vae=vae)
    make_eval_set(tmp_path / "validation", tmp_path / "eval", profile)
    result = experiment(
        assets,
        tmp_path / "cache",
        tmp_path / "eval",
        tmp_path / "run",
        profile,
        expert_steps=1,
        router_steps=1,
        device="cpu",
    )
    assert set(result) == {"base", "noise", "blur", "jpeg", "uniform", "constant", "time", "input", "both"}
    assert all(value["all"]["count"] == 4 for value in result.values())
    assert Image.open(tmp_path / "run/evaluation/both/000000-noise.png").size == (64, 64)
    memory = json.loads((tmp_path / "run/preflight.json").read_text())
    assert memory["status"] == "cpu_only_not_vram_verified"
    for task in ("noise", "blur", "jpeg"):
        assert (tmp_path / "run/bank" / task / "manifest.json").is_file()
