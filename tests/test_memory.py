"""CUDA API boundary regressions; these do not measure physical GPU memory usage."""

from types import SimpleNamespace

import pytest
import torch

from aoe_dit.config import get_profile
from aoe_dit.memory import MemoryGuard


@pytest.fixture
def cuda_boundary(monkeypatch):
    state = SimpleNamespace(
        current=2,
        total=96_000_000_000,
        free=89_000_000_000,
        reserved=4_000_000_000,
        allocated=3_000_000_000,
        native_bf16=True,
        selected=[],
        accounting_devices=[],
        fractions=[],
    )

    def select(index):
        state.selected.append(index)
        state.current = index

    def account(device):
        resolved = torch.device(device)
        state.accounting_devices.append(resolved)

    def memory_info(device):
        account(device)
        return state.free, state.total

    def allocated(device):
        account(device)
        return state.allocated

    def reserved(device):
        account(device)
        return state.reserved

    def fraction(value, device):
        account(device)
        state.fractions.append(value)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state.current)
    # Preserve PyTorch's real set_device argument validation. Only replace its C boundary.
    monkeypatch.setattr(torch._C, "_cuda_setDevice", select, raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: state.native_bf16 or including_emulation,
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", memory_info)
    monkeypatch.setattr(torch.cuda, "memory_allocated", allocated)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", allocated)
    monkeypatch.setattr(torch.cuda, "memory_reserved", reserved)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", reserved)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", fraction)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", account)
    monkeypatch.setattr(torch.cuda, "synchronize", account)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "Simulated CUDA boundary")
    return state


@pytest.mark.parametrize("device,index", [(None, 2), ("cuda:3", 3)])
def test_guard_resolves_default_device_and_accounts_on_selected_gpu(cuda_boundary, device, index):
    profile = get_profile("32gb")
    guard = MemoryGuard(profile) if device is None else MemoryGuard(profile, device)
    guard.sample("loaded")
    report = guard.report()

    assert guard.device == torch.device(f"cuda:{index}")
    assert cuda_boundary.selected == [index]
    assert cuda_boundary.accounting_devices
    assert all(d == torch.device(f"cuda:{index}") for d in cuda_boundary.accounting_devices)
    assert report["device"] == f"cuda:{index}"


@pytest.mark.parametrize("profile_name,expected", [("32gb", 27_000_000_000), ("80gb", 73_000_000_000)])
def test_profile_allocator_caps_include_external_usage_and_decimal_headroom(
    cuda_boundary, profile_name, expected
):
    guard = MemoryGuard(get_profile(profile_name), "cuda:0")
    report = guard.report()

    # 7 GB total usage comprises 4 GB PyTorch reservations plus 3 GB external usage.
    assert guard.allowed == expected
    assert cuda_boundary.fractions == [pytest.approx(expected / cuda_boundary.total)]
    assert report["allocator_limit_bytes"] == expected
    assert report["external_at_start_bytes"] == 3_000_000_000


def test_guard_refuses_preexisting_reservations_above_the_new_allocator_cap(cuda_boundary):
    cuda_boundary.reserved = 31_000_000_000
    cuda_boundary.allocated = 31_000_000_000
    cuda_boundary.free = cuda_boundary.total - cuda_boundary.reserved

    # Lowering the allocation fraction does not evict existing live tensors or cached blocks.
    with pytest.raises(RuntimeError, match="(?i)(reserv|budget|limit)"):
        MemoryGuard(get_profile("32gb"), "cuda:0")


def test_guard_requires_native_bf16_not_emulation(cuda_boundary):
    cuda_boundary.native_bf16 = False
    with pytest.raises(RuntimeError, match="BF16"):
        MemoryGuard(get_profile("32gb"), "cuda:0")


@pytest.mark.parametrize("profile_name,budget", [("32gb", 32_000_000_000), ("80gb", 80_000_000_000)])
def test_guard_rejects_sampled_whole_device_overrun_and_retains_evidence(
    cuda_boundary, profile_name, budget
):
    guard = MemoryGuard(get_profile(profile_name), "cuda:0")
    cuda_boundary.free = cuda_boundary.total - budget - 1

    with pytest.raises(RuntimeError, match="optimizer_step"):
        guard.sample("optimizer_step")
    assert guard.report()["max_sampled_device_used_bytes"] == budget + 1
    assert guard.samples[-1]["stage"] == "optimizer_step"


def test_profile_cap_cannot_exceed_physical_capacity(cuda_boundary):
    cuda_boundary.total = 24_000_000_000
    cuda_boundary.free = 22_000_000_000
    cuda_boundary.reserved = 1_000_000_000
    cuda_boundary.allocated = 1_000_000_000

    guard = MemoryGuard(get_profile("32gb"), "cuda:0")
    assert guard.allowed == 21_000_000_000
    assert cuda_boundary.fractions == [pytest.approx(21 / 24)]
