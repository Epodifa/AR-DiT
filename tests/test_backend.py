import torch

from aoe_dit.backend import predict_velocity, tiny_transformer
from aoe_dit.mixing import ExpertBank
from aoe_dit.router import Router


def test_real_dit4sr_architecture_frozen_router_backward():
    torch.manual_seed(5)
    model = tiny_transformer()
    bank = ExpertBank(model, rank=2)
    for layer in bank.layers.values():
        with torch.no_grad():
            for adapter in layer.adapters:
                adapter.b.normal_(std=0.05)
    bank.enable_checkpointing()
    router = Router()
    image = torch.rand(2, 3, 32, 32)
    time = torch.tensor([0.2, 0.8])
    alpha = router(image, time)
    before = {k: p.clone() for k, p in model.named_parameters()}
    result = predict_velocity(
        model,
        torch.randn(2, 16, 8, 8),
        torch.randn(2, 16, 8, 8),
        time * 1000,
        torch.randn(1, 6, 32),
        torch.randn(1, 16),
        alpha,
    )
    assert result.shape == (2, 16, 8, 8)
    result.square().mean().backward()
    assert sum(p.grad.abs().sum() for p in router.parameters() if p.grad is not None) > 0
    optimizer = torch.optim.AdamW(router.parameters(), lr=0.01)
    optimizer.step()
    for name, parameter in model.named_parameters():
        assert parameter.grad is None
        torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)


def test_router_ablation_condition_invariance():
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
