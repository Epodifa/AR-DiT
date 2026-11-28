"""Small CPU regressions for adaptive, sample-specific and regional routing."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from aoe_dit import AoE_DiT, MixedLinear, OptimizedSpatialCoefficientGenerator


def tiny_model(**kwargs):
    settings = dict(
        input_size=8, patch_size=2, in_channels=4, hidden_size=32,
        depth=1, num_heads=4, num_classes=5, n_basis=4, n_experts=8,
        use_expert_regularization=False,
    )
    settings.update(kwargs)
    return AoE_DiT(**settings)


def activate_prediction_path(model):
    """Represent trained weights; zero-initialized predictions hide routing bugs."""
    with torch.no_grad():
        model.final_layer.linear.weight.normal_(std=0.2)
        model.final_layer.linear.bias.normal_(std=0.1)
        for block in model.blocks:
            block.adaLN_modulation[-1].weight.normal_(std=0.1)
            block.adaLN_modulation[-1].bias.fill_(0.2)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("shape", [(2, 3), (2, 5, 3), (2, 2, 4, 3)])
def test_batch_mixed_linear_matches_independent_linear_maps(shape, bias):
    torch.manual_seed(101)
    layer = MixedLinear(3, 5, bias=bias, n_basis=3)
    x = torch.randn(shape)
    coeffs = torch.tensor([[0.2, 0.3, 0.5], [0.7, 0.1, 0.2]])
    expected = torch.stack([
        sum(coeffs[b, k] * F.linear(x[b], layer.weight[k],
                                  layer.bias[k] if bias else None)
            for k in range(3))
        for b in range(2)
    ])
    actual = layer(x, coeffs)
    assert actual is not None
    torch.testing.assert_close(actual, expected)


def test_global_mixed_linear_matches_weighted_basis_outputs():
    torch.manual_seed(102)
    layer = MixedLinear(3, 2, n_basis=3)
    x = torch.randn(2, 5, 3)
    coeffs = torch.tensor([0.1, 0.6, 0.3])
    expected = sum(coeffs[k] * F.linear(x, layer.weight[k], layer.bias[k])
                   for k in range(3))
    torch.testing.assert_close(layer(x, coeffs), expected)


def test_spatial_one_hot_routing_selects_a_different_basis_at_each_position():
    torch.manual_seed(103)
    layer = MixedLinear(3, 2, n_basis=3)
    x = torch.randn(2, 6, 3, requires_grad=True)
    selection = torch.tensor([[0, 1, 2, 2, 1, 0], [2, 0, 1, 0, 2, 1]])
    coeffs = F.one_hot(selection, 3).float().transpose(1, 2).reshape(2, 3, 2, 3)
    expected = torch.stack([
        torch.stack([F.linear(x[b, p], layer.weight[selection[b, p]],
                              layer.bias[selection[b, p]]) for p in range(6)])
        for b in range(2)
    ])
    actual = layer(x, coeffs)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(layer.weight.grad).all()


def test_incompatible_spatial_map_is_rejected_instead_of_averaged():
    layer = MixedLinear(3, 2, n_basis=4)
    with pytest.raises(ValueError):
        layer(torch.randn(2, 4, 3), torch.full((2, 4, 4, 4), 0.25))


def test_mismatched_coefficient_batch_is_rejected_instead_of_dropping_samples():
    layer = MixedLinear(3, 2, n_basis=4)
    with pytest.raises(ValueError):
        layer(torch.randn(2, 4, 3), torch.full((1, 4), 0.25))


@pytest.mark.parametrize("height,width", [(8, 8), (7, 9)])
def test_spatial_generator_preserves_image_resolution(height, width):
    torch.manual_seed(104)
    generator = OptimizedSpatialCoefficientGenerator(4, 32, 32, n_basis=4).eval()
    coeffs = generator(torch.randn(2, 4, height, width), torch.randn(2, 32))
    assert coeffs.shape == (2, 4, height, width)
    torch.testing.assert_close(coeffs.sum(1), torch.ones(2, height, width))


@pytest.mark.parametrize("patch_size", [1, 2, 4])
def test_model_returns_normalized_spatial_routing_on_the_patch_grid(patch_size):
    torch.manual_seed(105)
    model = tiny_model(patch_size=patch_size).eval()
    result = model(torch.randn(2, 4, 8, 8), torch.tensor([10, 900]), torch.tensor([1, 2]))
    coeffs = result["spatial_coeffs"]
    grid = 8 // patch_size
    assert coeffs.shape == (2, 4, grid, grid)
    torch.testing.assert_close(coeffs.sum(1), torch.ones(2, grid, grid))
    assert (coeffs.flatten(2).std(dim=2) > 0).any()
    assert result["output"].shape == (2, 8, 8, 8)


def test_spatial_routing_learns_from_every_routing_source():
    torch.manual_seed(106)
    model = tiny_model().eval()
    result = model(torch.randn(2, 4, 8, 8), torch.tensor([20, 900]), torch.tensor([1, 2]))
    coeffs = result["spatial_coeffs"]
    # A nonconstant probe prevents the simplex sum from yielding zero gradients.
    (coeffs * torch.randn_like(coeffs)).sum().backward()
    for name in ("timestep_coefficients", "content_processor", "adaptive_fusion",
                 "spatial_coeff_generator"):
        gradients = [p.grad for p in getattr(model, name).parameters() if p.requires_grad]
        assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
                   for g in gradients), f"No routing gradient reaches {name}"


@pytest.mark.parametrize("spatial", [False, True])
def test_prediction_is_independent_of_other_samples_in_evaluation(spatial):
    torch.manual_seed(107)
    model = tiny_model(use_spatial_coeffs=spatial).eval()
    activate_prediction_path(model)
    with torch.no_grad():
        model.timestep_coefficients.weight.zero_()
        model.timestep_coefficients.weight[0, 0] = 8
        model.timestep_coefficients.weight[-1, -1] = 8
        x = torch.randn(2, 4, 8, 8)
        t, y = torch.tensor([20, 900]), torch.tensor([1, 2])
        alone = model(x[:1], t[:1], y[:1])["output"]
        together = model(x, t, y)["output"][:1]
    torch.testing.assert_close(alone, together, rtol=1e-5, atol=2e-6)


def test_rearranging_regions_changes_prediction_even_when_mean_routing_is_equal():
    class FixedSpatialRouting(nn.Module):
        def __init__(self, routing):
            super().__init__()
            self.register_buffer("routing", routing)

        def forward(self, x, t_emb):
            return self.routing.expand(x.shape[0], -1, -1, -1)

    torch.manual_seed(108)
    model = tiny_model().eval()
    activate_prediction_path(model)
    routing = torch.zeros(1, 4, 8, 8)
    routing[:, 0, :, :4] = 1
    routing[:, 1, :, 4:] = 1
    x, t, y = torch.randn(1, 4, 8, 8), torch.tensor([20]), torch.tensor([1])
    with torch.no_grad():
        model.spatial_coeff_generator = FixedSpatialRouting(routing)
        first = model(x, t, y)["output"]
        model.spatial_coeff_generator = FixedSpatialRouting(routing.flip(-1))
        second = model(x, t, y)["output"]
    assert not torch.allclose(first, second, rtol=1e-5, atol=1e-6)


def test_constructed_transformer_blocks_start_as_identity_functions():
    torch.manual_seed(109)
    model = tiny_model().eval()
    tokens, condition = torch.randn(2, 16, 32), torch.randn(2, 32)
    coeffs = torch.full((2, 4), 0.25)
    for block in model.blocks:
        torch.testing.assert_close(block(tokens, condition, coeffs), tokens, rtol=0, atol=0)


def test_final_adaln_modulation_starts_at_zero():
    model = tiny_model()
    modulation = model.final_layer.adaLN_modulation(torch.randn(2, 32))
    torch.testing.assert_close(modulation, torch.zeros_like(modulation), rtol=0, atol=0)


@pytest.mark.parametrize("n_experts,n_basis", [(3, 4), (5, 3), (1, 1), (6, 4)])
def test_prior_supports_arbitrary_positive_expert_and_basis_counts(n_experts, n_basis):
    torch.manual_seed(110)
    model = tiny_model(n_experts=n_experts, n_basis=n_basis)
    loss = model.get_prior_loss()
    assert loss.shape == (n_experts,)
    assert torch.isfinite(loss).all()
    loss.mean().backward()
    assert torch.isfinite(model.timestep_coefficients.weight.grad).all()


@pytest.mark.parametrize("timesteps", [torch.tensor([0, 999]), torch.tensor([0.0, 999.5])])
def test_last_timestep_is_valid_when_expert_count_does_not_divide_1000(timesteps):
    torch.manual_seed(111)
    model = tiny_model(n_experts=6, n_basis=3, use_spatial_coeffs=False).eval()
    result = model(torch.randn(2, 4, 8, 8), timesteps, torch.tensor([1, 2]))
    expected = model.timestep_coefficients.weight[[0, 5]].softmax(-1)
    torch.testing.assert_close(result["timestep_coeffs"], expected)
    assert torch.isfinite(result["output"]).all()


@pytest.mark.parametrize("spatial", [False, True])
def test_training_forward_and_backward_are_finite(spatial):
    torch.manual_seed(112)
    model = tiny_model(use_spatial_coeffs=spatial, use_expert_regularization=True).train()
    activate_prediction_path(model)
    result = model(torch.randn(2, 4, 8, 8), torch.tensor([20, 900]), torch.tensor([1, 2]))
    loss = result["output"].square().mean() + result["reg_info"]["reg_loss"]
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


def test_cfg_preserves_legacy_three_channel_guidance_and_remaining_channels():
    torch.manual_seed(113)
    model = tiny_model(use_spatial_coeffs=False).eval()
    activate_prediction_path(model)
    x = torch.randn(4, 4, 8, 8)
    t = torch.tensor([20, 900, 20, 900])
    y = torch.tensor([1, 2, 5, 5])
    combined = torch.cat([x[:2], x[:2]])
    with torch.no_grad():
        raw = model(combined, t, y)["output"]
        guided = model.forward_with_cfg(x, t, y, cfg_scale=2.0)["output"]
    expected = raw[2:, :3] + 2.0 * (raw[:2, :3] - raw[2:, :3])
    torch.testing.assert_close(guided[:2, :3], expected)
    torch.testing.assert_close(guided[2:, :3], expected)
    torch.testing.assert_close(guided[:, 3:], raw[:, 3:])


@pytest.mark.parametrize("n_experts,n_basis", [(3, 4), (5, 3)])
def test_plain_dit_weights_expand_to_every_basis_with_arbitrary_expert_counts(n_experts, n_basis):
    torch.manual_seed(114)
    model = tiny_model(n_experts=n_experts, n_basis=n_basis)
    mixed_names = {name for name, module in model.named_modules() if isinstance(module, MixedLinear)}
    routing_prefixes = ("content_processor.", "adaptive_fusion.",
                        "spatial_coeff_generator.", "timestep_coefficients.")
    # Original DiT has these same parameter names, but only one weight/bias
    # per linear map and none of the added routing networks.
    plain_state = {}
    for name, parameter in model.state_dict().items():
        if name.startswith(routing_prefixes):
            continue
        shape = parameter.shape[1:] if name.rsplit(".", 1)[0] in mixed_names else parameter.shape
        plain_state[name] = torch.randn(shape, dtype=parameter.dtype)

    missing, unexpected = model.load_dit_state_dict(plain_state)
    assert not unexpected
    assert all(name.startswith(routing_prefixes) for name in missing)
    for name, parameter in model.state_dict().items():
        if name not in plain_state:
            continue
        if name.rsplit(".", 1)[0] in mixed_names:
            expected = plain_state[name].unsqueeze(0).expand_as(parameter)
        else:
            expected = plain_state[name]
        torch.testing.assert_close(parameter, expected)
    assert torch.isfinite(model.get_prior_loss()).all()


@pytest.mark.parametrize("spatial", [False, True])
def test_strict_checkpoint_round_trip_preserves_shapes_and_predictions(tmp_path, spatial):
    torch.manual_seed(115)
    model = tiny_model(n_experts=5, n_basis=3, use_spatial_coeffs=spatial).eval()
    activate_prediction_path(model)
    path = tmp_path / "checkpoint.pt"
    torch.save(model.state_dict(), path)
    restored = tiny_model(n_experts=5, n_basis=3, use_spatial_coeffs=spatial).eval()
    loaded = restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
    assert not loaded.missing_keys
    assert not loaded.unexpected_keys
    assert {k: v.shape for k, v in model.state_dict().items()} == {
        k: v.shape for k, v in restored.state_dict().items()
    }
    x, t, y = torch.randn(2, 4, 8, 8), torch.tensor([20, 999]), torch.tensor([1, 2])
    with torch.no_grad():
        torch.testing.assert_close(model(x, t, y)["output"], restored(x, t, y)["output"])


@pytest.mark.parametrize("bad_timestep", [-1.0, 1000.0, float("nan")])
def test_invalid_timesteps_raise_a_clear_value_error(bad_timestep):
    model = tiny_model().eval()
    with pytest.raises(ValueError, match="[Tt]imestep"):
        model(torch.randn(2, 4, 8, 8), torch.tensor([20.0, bad_timestep]), torch.tensor([1, 2]))


@pytest.mark.parametrize("spatial", [False, True])
def test_bfloat16_prediction_loss_backpropagates_through_every_routing_and_transformer_path(spatial):
    torch.manual_seed(116)
    model = tiny_model(use_spatial_coeffs=spatial).train()
    activate_prediction_path(model)
    x, t, y = torch.randn(2, 4, 8, 8), torch.tensor([20, 900]), torch.tensor([1, 2])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = model(x, t, y)
        # Deliberately exclude auxiliary losses: the denoising prediction
        # itself must train both the routers and the basis-weighted blocks.
        loss = result["output"].float().square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    paths = [
        ("timestep router", model.timestep_coefficients),
        ("content router", model.content_processor),
        ("adaptive fusion", model.adaptive_fusion),
        ("attention QKV", model.blocks[0].attn.qkv),
        ("attention projection", model.blocks[0].attn.proj),
        ("MLP first projection", model.blocks[0].mlp.fc1),
        ("MLP second projection", model.blocks[0].mlp.fc2),
    ]
    if spatial:
        paths.append(("spatial router", model.spatial_coeff_generator))
    for name, module in paths:
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads, f"Prediction loss has no gradient path to {name}"
        assert all(torch.isfinite(g).all() for g in grads), f"Nonfinite gradient in {name}"
        assert any(g.abs().sum() > 0 for g in grads), f"Only zero gradients in {name}"
