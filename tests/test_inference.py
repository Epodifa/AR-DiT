import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from aoe_dit.backend import tiny_transformer
from aoe_dit.inference import denoise
from aoe_dit.mixing import ExpertBank
from aoe_dit.router import Router
from aoe_dit.tasks import PHOTO_TASKS


def test_denoise_reproducible_with_image_and_time_routing(monkeypatch):
    torch.manual_seed(1)
    model = tiny_transformer().eval()
    bank = ExpertBank(model, rank=2)
    with torch.no_grad():
        for layer in bank.layers.values():
            for adapter in layer.adapters:
                adapter.b.normal_(std=0.01)
    router = Router().eval()
    observed_time, forwards, encodings = [], [], []
    coefficients = router.coefficients

    def record_time(features, timestep):
        observed_time.append(timestep.detach().clone())
        return coefficients(features, timestep)

    monkeypatch.setattr(router, "coefficients", record_time)
    handle = model.register_forward_hook(lambda *args: forwards.append(True))
    encoder_handle = router.encoder.register_forward_hook(lambda *args: encodings.append(True))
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
    handle.remove()
    encoder_handle.remove()
    assert len(forwards) == kwargs["steps"]
    assert len(encodings) == 1
    expected_time = torch.tensor([row["t"] for row in trace]) / kwargs["scheduler"].config.num_train_timesteps
    torch.testing.assert_close(torch.cat(observed_time), expected_time)
    again, _ = denoise(**kwargs)
    torch.testing.assert_close(first, again, atol=0, rtol=0)
    assert first.shape == (1, 16, 8, 8)
    assert trace[0]["t"] > trace[-1]["t"]
    assert trace[0]["alpha"] != trace[-1]["alpha"]
    uniform, _ = denoise(**kwargs, policy="uniform")
    assert not torch.equal(first, uniform)
    changed_image, changed_trace = denoise(**{**kwargs, "image": 1 - kwargs["image"]})
    assert changed_trace[0]["alpha"] != trace[0]["alpha"]
    assert not torch.equal(first, changed_image)


@pytest.mark.parametrize("policy", ["learned", "argmax", "uniform", "base", *PHOTO_TASKS])
def test_seven_expert_inference_policies_use_the_declared_order(policy):
    torch.set_num_threads(1)
    tasks = tuple(reversed(PHOTO_TASKS))
    model = tiny_transformer().eval()
    ExpertBank(model, rank=2, tasks=tasks)
    router = Router(experts=len(tasks)).eval()
    latent, trace = denoise(
        model,
        FlowMatchEulerDiscreteScheduler(),
        torch.randn(1, 16, 8, 8),
        torch.rand(1, 3, 16, 16),
        torch.randn(1, 5, 32),
        torch.randn(1, 16),
        router,
        steps=2,
        seed=1,
        device="cpu",
        dtype=torch.float32,
        policy=policy,
        tasks=tasks,
    )
    assert torch.isfinite(latent).all()
    alpha = torch.tensor(trace[0]["alpha"])
    assert alpha.shape == (1, 7)
    if policy == "base":
        assert not alpha.any()
    else:
        torch.testing.assert_close(alpha.sum(-1), torch.ones(1))
    if policy in tasks:
        assert alpha[0, tasks.index(policy)] == 1
    if policy == "argmax":
        assert int((alpha > 0).sum()) == 1
    if policy == "uniform":
        torch.testing.assert_close(alpha, torch.full((1, 7), 1 / 7))
