"""A measured CUDA budget, not a claim based on parameter count alone."""

import platform
import time
from contextlib import contextmanager, nullcontext

import torch

from .checkpoints import write_json


def allocator_budget(total, free, reserved, budget_gb, reserve_gb):
    # Use decimal GB so a requested 32 GB does not silently become 34.36 GB.
    external = max(0, total - free - reserved)
    allowed = min(total, int(budget_gb * 1e9)) - external - int(reserve_gb * 1e9)
    if allowed <= 0:
        raise RuntimeError("No available GPU memory after existing usage and safety reserve")
    return allowed


class MemoryGuard:
    def __init__(self, profile, device="cuda"):
        self.profile, self.device = profile, torch.device(device)
        self.started = time.monotonic()
        self.samples = []
        self.allowed = None
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA is unavailable; run smoke on CPU, or use a CUDA GPU for real experiments"
                )
            # set_device requires an explicit index even when the CLI accepts "cuda".
            # https://docs.pytorch.org/docs/2.9/generated/torch.cuda.set_device.html
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("These profiles require a BF16-capable CUDA GPU (Ampere or later)")
            free, total = torch.cuda.mem_get_info(self.device)
            reserved = torch.cuda.memory_reserved(self.device)
            self.allowed = allocator_budget(total, free, reserved, profile.budget_gb, profile.reserve_gb)
            self.external_at_start = max(0, total - free - reserved)
            if reserved > self.allowed:
                raise RuntimeError(
                    "Existing PyTorch reservations exceed the allocator budget; release them first"
                )
            # This caps PyTorch's caching allocator only. Driver/context/workspace usage
            # is covered by headroom and sampled with mem_get_info, not by this API.
            # https://docs.pytorch.org/docs/2.9/generated/torch.cuda.memory.set_per_process_memory_fraction.html
            torch.cuda.set_per_process_memory_fraction(self.allowed / total, self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        elif self.device.type != "cpu":
            raise ValueError("Supported devices: CUDA for experiments; CPU for contracts/cache")

    def sample(self, stage):
        if self.device.type != "cuda":
            return
        torch.cuda.synchronize(self.device)
        free, total = torch.cuda.mem_get_info(self.device)
        current = total - free
        sample = {
            "stage": stage,
            "device_used_bytes": current,
            "allocated_bytes": torch.cuda.memory_allocated(self.device),
            "reserved_bytes": torch.cuda.memory_reserved(self.device),
        }
        self.samples.append(sample)
        if current > self.profile.budget_gb * 1e9:
            raise RuntimeError(f"Observed total GPU usage exceeds {self.profile.budget_gb} GB at {stage}")

    def report(self):
        report = {
            "profile": self.profile.to_dict(),
            "device": str(self.device),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "seconds": time.monotonic() - self.started,
            "samples": self.samples,
            "cuda_measured": self.device.type == "cuda",
            "allocator_limit_bytes": self.allowed,
            "scope": "PyTorch peaks plus sampled whole-device usage; non-PyTorch transient peaks are not measured",
        }
        if self.device.type == "cuda":
            report.update(
                {
                    "gpu": torch.cuda.get_device_name(self.device),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
                    "external_at_start_bytes": self.external_at_start,
                    "max_sampled_device_used_bytes": max(
                        (s["device_used_bytes"] for s in self.samples), default=0
                    ),
                }
            )
        return report


def autocast_context(device, dtype):
    return torch.autocast("cuda", dtype=dtype) if torch.device(device).type == "cuda" else nullcontext()


@contextmanager
def memory_run(profile, device, report_path):
    """Keep a failure report even when CUDA setup or model loading fails."""
    guard = None
    outcome = {"status": "running"}
    try:
        guard = MemoryGuard(profile, device)
        yield guard
        guard.sample("completed")
    except Exception as error:
        outcome = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        raise
    else:
        outcome["status"] = "completed" if guard.device.type == "cuda" else "cpu_only_not_vram_verified"
    finally:
        report = (
            guard.report()
            if guard is not None
            else {"cuda_measured": False, "profile": profile.to_dict(), "device": str(device)}
        )
        write_json(report_path, {**report, **outcome})
