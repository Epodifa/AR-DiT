import math

import pytest
import torch

from aoe_dit.data import assert_disjoint
from aoe_dit.evaluation import metrics


def test_quality_metrics_match_identity_and_known_error():
    image = torch.rand(3, 32, 32)
    exact = metrics(image, image)
    assert math.isinf(exact["psnr_rgb"])
    assert abs(exact["ssim_rgb"] - 1) < 1e-6
    black = torch.zeros(3, 32, 32)
    grey = torch.full_like(black, 0.1)
    result = metrics(black, grey)
    assert abs(result["psnr_rgb"] - 20) < 1e-5
    assert result["ssim_rgb"] < 0.1


def test_validation_leakage_rejected_even_when_filenames_differ():
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint({"sources": {"a.png": "same-hash"}}, {"sources": {"renamed.png": "same-hash"}})
