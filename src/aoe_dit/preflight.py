"""Measure real CUDA optimizer steps before committing to a training run."""

import gc
from pathlib import Path

import torch

from .assets import load_text
from .backend import load_scheduler, load_transformer
from .checkpoints import load_bank, write_json
from .memory import MemoryGuard
from .mixing import ExpertBank
from .router import DEFAULT_ARCHITECTURE, Router
from .training import train_update


def preflight(
    assets,
    output,
    profile,
    bank_dir=None,
    updates=3,
    device="cuda",
    seed=11,
    router_architecture=DEFAULT_ARCHITECTURE,
):
    if updates < 2:
        raise ValueError("Use at least two optimizer updates to include persistent Adam state")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}")
    guard = None
    report = {
        "status": "running",
        "probe_data": "synthetic tensors with real production shapes",
        "synthetic_probe_experts": bank_dir is None,
        "updates_per_stage": updates,
        "router_architecture": router_architecture,
    }
    try:
        guard = MemoryGuard(profile, device)
        torch.manual_seed(seed)
        dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        model = load_transformer(assets, device, dtype)
        bank = ExpertBank(model, profile.rank)
        if profile.checkpointing:
            bank.enable_checkpointing()
        scheduler = load_scheduler(assets)
        text, pooled = load_text(assets)
        text, pooled = text.to(device, dtype), pooled.to(device, dtype)
        size, batch_size = profile.hr_size // 8, profile.microbatch
        batch = {
            "hr": torch.randn(batch_size, 16, size, size),
            "lr": torch.randn(batch_size, 16, size, size),
            "image": torch.rand(
                batch_size, 3, profile.hr_size // profile.scale, profile.hr_size // profile.scale
            ),
        }
        batches = [batch] * profile.accumulation
        params = bank.train_expert("noise")
        report["expert_parameters_each"] = sum(p.numel() for p in params)
        report["base_parameters"] = sum(p.numel() for p in model.parameters()) - (
            report["expert_parameters_each"] * len(bank.tasks)
        )
        optimizer = torch.optim.AdamW(params, lr=1e-4, foreach=False)
        for update in range(updates):
            train_update(
                model,
                bank,
                None,
                optimizer,
                batches,
                scheduler,
                text,
                pooled,
                device,
                dtype,
                seed + update,
                task="noise",
                guard=guard,
            )
        report["expert_training_memory"] = guard.report()
        bank.freeze()
        del optimizer, params
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        if bank_dir:
            load_bank(bank, bank_dir)
        else:
            # Probe-only nonidentical frozen experts, NEVER exported as trained experts.
            with torch.no_grad():
                for layer in bank.layers.values():
                    for adapter in layer.adapters:
                        adapter.b.normal_(std=0.001)
        router = Router(architecture=router_architecture).to(device)
        report["router"] = router.specification()
        report["router_parameters"] = sum(p.numel() for p in router.parameters())
        optimizer = torch.optim.AdamW(router.parameters(), lr=3e-4, foreach=False)
        for update in range(updates):
            train_update(
                model,
                bank,
                router,
                optimizer,
                batches,
                scheduler,
                text,
                pooled,
                device,
                dtype,
                seed + update,
                guard=guard,
            )
        report["status"] = "passed" if guard.device.type == "cuda" else "cpu_only_not_vram_verified"
    except Exception as error:
        report.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    finally:
        report["memory"] = (
            guard.report()
            if guard is not None
            else {"cuda_measured": False, "profile": profile.to_dict(), "device": str(device)}
        )
        write_json(output, report)
    return report
