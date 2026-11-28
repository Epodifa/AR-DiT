import torch

from aoe_dit import EnhancedExpertRegularizer


def test_balancing_uses_probability_kl_and_minimum_usage_threshold():
    regularizer = EnhancedExpertRegularizer(n_basis=2, min_usage=0.1)
    balanced = regularizer(torch.tensor([[0.5, 0.5]]))
    assert balanced['min_usage_loss'].item() == 0
    collapsed = regularizer(torch.tensor([[0.99, 0.01]]))
    expected = (torch.tensor([0.5, 0.5]) *
                (torch.tensor([0.5, 0.5]).log() - torch.tensor([0.99, 0.01]).log())).sum()
    torch.testing.assert_close(collapsed['balance_loss'], expected)
    assert collapsed['min_usage_loss'].item() > 0


def test_single_basis_single_pixel_has_finite_metrics_and_gradients():
    coeffs = torch.ones(1, 1, 1, 1, requires_grad=True)
    info = EnhancedExpertRegularizer(n_basis=1)(coeffs)
    for value in info.values():
        assert isinstance(value, torch.Tensor)
        assert torch.isfinite(value).all()
    info['reg_loss'].backward()
    assert torch.isfinite(coeffs.grad).all()


def test_z_loss_requires_unnormalized_router_logits():
    logits = torch.tensor([[1., 2.]], requires_grad=True)
    coeffs = logits.softmax(dim=1)
    regularizer = EnhancedExpertRegularizer(n_basis=2)
    assert regularizer(coeffs)['z_loss'].item() == 0
    info = regularizer(coeffs, logits=logits)
    torch.testing.assert_close(info['z_loss'], 0.001 * logits.logsumexp(dim=1).square().mean())
    info['reg_loss'].backward()
    assert torch.isfinite(logits.grad).all()
