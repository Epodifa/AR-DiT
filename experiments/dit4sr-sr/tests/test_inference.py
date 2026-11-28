import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from aoe_dit.backend import tiny_transformer
from aoe_dit.inference import denoise
from aoe_dit.mixing import ExpertBank
from aoe_dit.router import Router


def test_denoise_reproducible_with_image_and_time_routing():
    torch.manual_seed(1)
    model = tiny_transformer().eval()
    bank = ExpertBank(model, rank=2)
    with torch.no_grad():
        for layer in bank.layers.values():
            for adapter in layer.adapters:
                adapter.b.normal_(std=0.01)
    router = Router().eval()
    kwargs = {
        "model": model,
        "scheduler": FlowMatchEulerDiscreteScheduler(shift=3),
        "low_resolution": torch.randn(1, 16, 8, 8),
        "image": torch.rand(1, 3, 16, 16),
        "text": torch.randn(1, 5, 32),
        "pooled": torch.randn(1, 16),
        "router": router,
        "steps": 3,
        "seed": 42,
        "device": "cpu",
        "dtype": torch.float32,
    }
    first, trace = denoise(**kwargs)
    again, _ = denoise(**kwargs)
    torch.testing.assert_close(first, again, atol=0, rtol=0)
    assert first.shape == (1, 16, 8, 8)
    assert trace[0]["t"] > trace[-1]["t"]
    assert trace[0]["alpha"] != trace[-1]["alpha"]
    uniform, _ = denoise(**kwargs, policy="uniform")
    assert not torch.equal(first, uniform)
