import torch
from torch import nn
from torch.nn import functional as F

from aoe_dit.mixing import CheckpointBlock, ExpertLinear, mixture


def make_layer():
    torch.manual_seed(7)
    layer = ExpertLinear(nn.Linear(5, 4), experts=3, rank=2, scale=0.5)
    with torch.no_grad():
        for expert in layer.adapters:
            expert.b.normal_()
    return layer


def test_mixture_equals_per_sample_parameter_sum_and_not_factor_average():
    layer = make_layer().double()
    x = torch.randn(2, 6, 5, dtype=torch.double)
    alpha = torch.tensor([[0.2, 0.3, 0.5], [0.7, 0.2, 0.1]], dtype=torch.double)
    with mixture(alpha):
        actual = layer(x)
    expected = torch.stack(
        [
            F.linear(
                x[i],
                layer.base.weight
                + sum(alpha[i, k] * layer.scale * (e.b @ e.a) for k, e in enumerate(layer.adapters)),
                layer.base.bias,
            )
            for i in range(2)
        ]
    )
    torch.testing.assert_close(actual, expected)


def test_frozen_experts_still_propagate_router_gradient():
    layer = make_layer().requires_grad_(False)
    before = {k: v.clone() for k, v in layer.state_dict().items()}
    logits = nn.Parameter(torch.tensor([[0.1, -0.2, 0.3]]))
    optimizer = torch.optim.Adam([logits], lr=0.01)
    with mixture(logits.softmax(-1)):
        layer(torch.ones(1, 3, 5)).square().mean().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
    optimizer.step()
    for k, value in layer.state_dict().items():
        torch.testing.assert_close(value, before[k], rtol=0, atol=0)
    assert all(p.grad is None for p in layer.parameters())


def test_checkpoint_recompute_restores_each_forward_coefficients():
    layer = make_layer().requires_grad_(False)
    block = CheckpointBlock(nn.Sequential(layer, nn.SiLU()), enabled=True)
    x = torch.randn(1, 3, 5)
    a = nn.Parameter(torch.randn(1, 3))
    b = nn.Parameter(torch.randn(1, 3))
    with mixture(a.softmax(-1)):
        first = block(x)
    with mixture(b.softmax(-1)):
        second = block(x * 2)
    # Backward occurs AFTER both contexts have closed. Recompute must not use b for a.
    (first.square().sum() + second.square().sum()).backward()
    actual_a, actual_b = a.grad.clone(), b.grad.clone()
    a.grad = b.grad = None
    with mixture(a.softmax(-1)):
        reference_a = F.silu(layer(x))
    with mixture(b.softmax(-1)):
        reference_b = F.silu(layer(x * 2))
    (reference_a.square().sum() + reference_b.square().sum()).backward()
    torch.testing.assert_close(actual_a, a.grad)
    torch.testing.assert_close(actual_b, b.grad)


def test_missing_mixture_fails_instead_of_silently_averaging():
    import pytest

    with pytest.raises(RuntimeError, match="mixture"):
        make_layer()(torch.ones(1, 5))
