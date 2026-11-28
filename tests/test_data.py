import numpy as np
import pytest
import torch
from PIL import Image

from aoe_dit.data import blend_tiles, degrade, image_tensor, tile_positions


def test_task_degradation_is_reproducible_and_distinct():
    pattern = np.random.default_rng(4).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    image = Image.fromarray(pattern)
    outputs = []
    for task in ("noise", "blur", "jpeg", "mixed"):
        a, info = degrade(image, task, scale=4, seed=100)
        b, _ = degrade(image, task, scale=4, seed=100)
        assert a.size == (16, 16)
        assert info["task"] == task
        assert np.array_equal(np.asarray(a), np.asarray(b))
        outputs.append(np.asarray(a))
    assert all(not np.array_equal(outputs[0], other) for other in outputs[1:])
    assert image_tensor(image).shape == (3, 64, 64)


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
