import numpy as np
import pytest
import torch
from PIL import Image

from aoe_dit.checkpoints import write_json
from aoe_dit.config import BASE_REPO, BASE_REVISION
from aoe_dit.data import LatentCache, blend_tiles, degrade, image_tensor, tile_positions
from aoe_dit.tasks import LEGACY_TASKS, PHOTO_TASKS


def test_task_degradation_is_reproducible_and_distinct():
    pattern = np.random.default_rng(4).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    image = Image.fromarray(pattern)
    outputs = []
    for task in (*PHOTO_TASKS, "mixed"):
        a, info = degrade(image, task, scale=4, seed=100)
        b, _ = degrade(image, task, scale=4, seed=100)
        assert a.size == (16, 16)
        assert info["task"] == task
        assert np.array_equal(np.asarray(a), np.asarray(b))
        outputs.append(np.asarray(a))
    assert all(not np.array_equal(outputs[0], other) for other in outputs[1:])
    assert image_tensor(image).shape == (3, 64, 64)


def test_new_degradations_have_expected_physical_effects():
    image = Image.fromarray(np.full((64, 64, 3), 160, dtype=np.uint8))
    dark, _ = degrade(image, "lowlight", scale=1, seed=5)
    assert np.asarray(dark).mean() < np.asarray(image).mean() * 0.75
    black = Image.new("RGB", (64, 64))
    hazy, info = degrade(black, "haze", scale=1, seed=5)
    assert np.asarray(hazy).mean() > 0
    assert 0 < info["transmission_min"] <= info["transmission_max"] < 1
    # Normalized blur kernels preserve constant colors, including borders.
    for task in ("motion", "defocus"):
        result, _ = degrade(image, task, scale=1, seed=5)
        np.testing.assert_array_equal(np.asarray(result), np.asarray(image))
    impulse = np.zeros((65, 65, 3), dtype=np.uint8)
    impulse[32, 32] = 255
    motion, _ = degrade(Image.fromarray(impulse), "motion", scale=1, seed=6)
    defocus, _ = degrade(Image.fromarray(impulse), "defocus", scale=1, seed=6)
    assert not np.array_equal(np.asarray(motion), np.asarray(defocus))
    for result in (motion, defocus):
        assert 0 < np.asarray(result).max() < 255


def test_photo_mixtures_use_selected_tasks_and_at_most_one_blur():
    image = Image.fromarray(np.random.default_rng(2).integers(0, 256, (64, 64, 3), dtype=np.uint8))
    seen = set()
    for seed in range(40):
        a, info = degrade(image, "mixed", seed=seed, tasks=PHOTO_TASKS)
        b, repeated = degrade(image, "mixed", seed=seed, tasks=PHOTO_TASKS)
        assert info == repeated
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        components = set(info["components"])
        assert 2 <= len(components) <= 3
        assert len(components & {"blur", "motion", "defocus"}) <= 1
        seen.update(components)
    assert seen == set(PHOTO_TASKS)
    _, info = degrade(image, "mixed", tasks=("motion", "jpeg"))
    assert set(info["components"]) == {"motion", "jpeg"}


def test_cache_subsets_exclude_mixtures_outside_the_selected_bank(tmp_path):
    manifest = {
        "format": "aoe-latents-v1",
        "vae": f"{BASE_REPO}@{BASE_REVISION}",
        "hr_size": 64,
        "scale": 4,
        "tasks": list(PHOTO_TASKS),
        "records": [{"task": task} for task in PHOTO_TASKS]
        + [
            {"task": "mixed", "degradation": {"components": ["noise", "jpeg"]}},
            {"task": "mixed", "degradation": {"components": ["motion", "haze"]}},
        ],
    }
    write_json(tmp_path / "manifest.json", manifest)
    assert len(LatentCache(tmp_path, tasks=LEGACY_TASKS)) == 4
    assert len(LatentCache(tmp_path, task="motion")) == 1
    assert len(LatentCache(tmp_path)) == 9
    manifest["tasks"] = list(LEGACY_TASKS)
    write_json(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="cover"):
        LatentCache(tmp_path, tasks=PHOTO_TASKS)


def test_square_tile_coverage_handles_rectangles_and_tiny_inputs():
    for height, width in ((83, 137), (19, 7), (64, 64), (65, 65)):
        source = torch.rand(3, height, width)
        positions = tile_positions(height, width, size=64, overlap=16)
        padded = torch.nn.functional.pad(source, (0, max(0, 64 - width), 0, max(0, 64 - height)))
        tiles = [(y, x, padded[:, y : y + 64, x : x + 64]) for y, x in positions]
        result = blend_tiles(tiles, height, width, size=64)
        torch.testing.assert_close(source, result, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="overlap"):
        tile_positions(100, 100, 64, 64)
