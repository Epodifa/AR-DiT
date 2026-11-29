from contextlib import nullcontext

import pytest
import torch

from aoe_dit.backend import predict_velocity, tiny_transformer
from aoe_dit.mixing import ExpertBank
from aoe_dit.router import Router
from aoe_dit.tasks import PHOTO_TASKS


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_dit4sr_architecture_frozen_router_backward(dtype):
    torch.manual_seed(5)
    model = tiny_transformer().to(dtype=dtype)
    bank = ExpertBank(model, rank=2, tasks=PHOTO_TASKS)
    for layer in bank.layers.values():
        with torch.no_grad():
            for adapter in layer.adapters:
                adapter.b.normal_(std=0.05)
    bank.enable_checkpointing()
    router = Router(experts=len(PHOTO_TASKS))
    image = torch.rand(2, 3, 32, 32)
    time = torch.tensor([0.2, 0.8])
    before = {k: p.clone() for k, p in model.named_parameters()}
    # Exercise the production mixed dtypes and checkpoint autocast contract on CPU.
    # This verifies gradients, not CUDA kernel behavior or VRAM usage.
    context = torch.autocast("cpu", dtype=dtype) if dtype == torch.bfloat16 else nullcontext()
    with context:
        alpha = router(image, time)
        result = predict_velocity(
            model,
            torch.randn(2, 16, 8, 8).to(dtype),
            torch.randn(2, 16, 8, 8).to(dtype),
            time * 1000,
            torch.randn(1, 6, 32),
            torch.randn(1, 16),
            alpha,
        )
    assert result.shape == (2, 16, 8, 8)
    result.square().mean().backward()
    for module in (router.encoder, router.head):
        assert sum(p.grad.abs().sum() for p in module.parameters() if p.grad is not None) > 0
    optimizer = torch.optim.AdamW(router.parameters(), lr=0.01)
    optimizer.step()
    for name, parameter in model.named_parameters():
        assert parameter.grad is None
        torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)
    assert all(
        p.dtype == torch.float32 for layer in bank.layers.values() for p in layer.adapters.parameters()
    )


def test_router_ablation_condition_invariance():
    torch.manual_seed(13)
    image = torch.rand(2, 3, 32, 32)
    t = torch.tensor([0.1, 0.9])
    for mode in ("constant", "time", "input", "both"):
        router = Router(mode=mode)
        alpha = router(image, t)
        torch.testing.assert_close(alpha.sum(-1), torch.ones(2))
        if mode in ("constant", "time"):
            torch.testing.assert_close(alpha, router(1 - image, t))
        else:
            assert not torch.allclose(alpha, router(1 - image, t))
        if mode in ("constant", "input"):
            torch.testing.assert_close(alpha, router(image, 1 - t))
        else:
            assert not torch.allclose(alpha, router(image, 1 - t))


def test_router_conditions_are_differentiable_and_independent_per_sample():
    torch.manual_seed(9)
    router = Router()
    image = torch.rand(3, 3, 24, 24, requires_grad=True)
    timestep = torch.tensor([0.1, 0.5, 0.9], requires_grad=True)
    alpha = router(image, timestep)
    image_grad, time_grad = torch.autograd.grad(alpha[:, 0].sum(), (image, timestep))
    assert (image_grad.flatten(1).abs().sum(1) > 0).all()
    assert (time_grad.abs() > 0).all()
    assert (alpha >= 0).all()
    torch.testing.assert_close(alpha.sum(-1), torch.ones(3))
    order = torch.tensor([2, 0, 1])
    torch.testing.assert_close(router(image[order], timestep[order]), alpha[order])
    single = torch.cat([router(image[i : i + 1], timestep[i : i + 1]) for i in range(3)])
    torch.testing.assert_close(single, alpha)
