import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from aoe_dit.backend import tiny_transformer
from aoe_dit.memory import allocator_budget
from aoe_dit.mixing import ExpertBank
from aoe_dit.router import Router
from aoe_dit.training import flow_loss, sample_flow, train_update


def test_flow_target_and_reconstruction_loss_agree_at_ground_truth():
    clean = torch.randn(2, 16, 8, 8)
    scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
    noisy, target, time, sigma = sample_flow(clean, scheduler, torch.Generator().manual_seed(3))
    recovered = noisy - sigma * target
    torch.testing.assert_close(recovered, clean)
    assert flow_loss(target, target, noisy, clean, sigma, "velocity") == 0
    assert flow_loss(target, target, noisy, clean, sigma, "reconstruction") < 1e-12
    torch.testing.assert_close(time / 1000, sigma.flatten())


def test_two_stage_training_updates_only_intended_parameters():
    torch.manual_seed(20)
    model = tiny_transformer()
    bank = ExpertBank(model, rank=2)
    bank.enable_checkpointing()
    batch = {
        "hr": torch.randn(1, 16, 8, 8),
        "lr": torch.randn(1, 16, 8, 8),
        "image": torch.rand(1, 3, 16, 16),
    }
    text, pooled = torch.randn(1, 5, 32), torch.randn(1, 16)
    scheduler = FlowMatchEulerDiscreteScheduler()
    optimizer = torch.optim.AdamW(bank.train_expert("noise"), lr=0.01)
    before = {task: bank.expert_tensors(task) for task in bank.tasks}
    # CPU tensors returned by export may share storage; clone for a real freeze assertion.
    before = {task: {k: v.clone() for k, v in tensors.items()} for task, tensors in before.items()}
    loss = train_update(
        model,
        bank,
        None,
        optimizer,
        [batch],
        scheduler,
        text,
        pooled,
        "cpu",
        torch.float32,
        seed=2,
        task="noise",
    )
    assert loss > 0
    after = {task: bank.expert_tensors(task) for task in bank.tasks}
    assert any(not torch.equal(before["noise"][k], v) for k, v in after["noise"].items())
    for task in ("blur", "jpeg"):
        assert all(torch.equal(before[task][k], v) for k, v in after[task].items())
    bank.freeze()
    router = Router()
    frozen = {name: p.clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(router.parameters(), lr=0.01)
    params = {name: p.clone() for name, p in router.named_parameters()}
    train_update(
        model, bank, router, optimizer, [batch, batch], scheduler, text, pooled, "cpu", torch.float32, seed=4
    )
    assert any(not torch.equal(params[n], p) for n, p in router.named_parameters())
    assert all(torch.equal(frozen[n], p) for n, p in model.named_parameters())
    assert all(p.grad is None for p in model.parameters())


def test_budget_uses_decimal_gb_and_accounts_for_existing_gpu_usage():
    allowed = allocator_budget(
        total=34_359_738_368, free=33_359_738_368, reserved=0, budget_gb=32, reserve_gb=2
    )
    assert allowed == 29_000_000_000
    with pytest.raises(RuntimeError, match="available"):
        allocator_budget(total=8_000_000_000, free=1_000_000_000, reserved=0, budget_gb=32, reserve_gb=2)


def test_preflight_preserves_failure_report_without_cuda(tmp_path, monkeypatch):
    import json

    from aoe_dit.config import get_profile
    from aoe_dit.preflight import preflight

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    report = tmp_path / "preflight.json"
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        preflight(tmp_path, report, get_profile("32gb"))
    data = json.loads(report.read_text())
    assert data["status"] == "failed"
    assert data["memory"]["cuda_measured"] is False
