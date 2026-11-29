"""Offline architecture/gradient/checkpoint smoke test. No quality or VRAM claims."""

import time
from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from .backend import tiny_transformer
from .checkpoints import (
    bank_fingerprint,
    load_bank,
    load_router,
    save_bank_manifest,
    save_expert,
    save_router,
    write_json,
)
from .inference import denoise
from .mixing import ExpertBank
from .router import DEFAULT_ARCHITECTURE, Router
from .tasks import PHOTO_TASKS, validate_tasks
from .training import train_update

SMOKE_BACKBONE = "aoe-smoke/random-tiny-dit4sr-v1"


def smoke(output, router_architecture=DEFAULT_ARCHITECTURE, tasks=PHOTO_TASKS):
    tasks = validate_tasks(tasks)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new smoke output directory")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)
    timer = time.monotonic()
    model = tiny_transformer().eval()
    bank = ExpertBank(model, rank=2, tasks=tasks)
    bank.enable_checkpointing()
    batch = {
        "hr": torch.randn(1, 16, 8, 8),
        "lr": torch.randn(1, 16, 8, 8),
        "image": torch.rand(1, 3, 16, 16),
    }
    text, pooled = torch.randn(1, 6, 32), torch.randn(1, 16)
    scheduler = FlowMatchEulerDiscreteScheduler(shift=3)
    losses = {}
    for task in bank.tasks:
        optimizer = torch.optim.AdamW(bank.train_expert(task), lr=1e-3, foreach=False)
        losses[task] = train_update(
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
            seed=5,
            task=task,
        )
        save_expert(
            bank, task, output / "bank" / task, {"steps": 1, "purpose": "smoke only"}, backbone=SMOKE_BACKBONE
        )
    save_bank_manifest(output / "bank", tasks)
    load_bank(bank, output / "bank", backbone=SMOKE_BACKBONE)
    before = {key: value.detach().clone() for key, value in model.named_parameters()}
    router = Router(experts=len(tasks), architecture=router_architecture)
    optimizer = torch.optim.AdamW(router.parameters(), lr=1e-3, foreach=False)
    losses["router"] = train_update(
        model, bank, router, optimizer, [batch, batch], scheduler, text, pooled, "cpu", torch.float32, seed=9
    )
    frozen = all(
        torch.equal(value, before[key]) and value.grad is None for key, value in model.named_parameters()
    )
    if not frozen:
        raise AssertionError("Frozen expert/backbone tensors changed")
    fingerprint = bank_fingerprint(output / "bank")
    save_router(
        router,
        output / "router",
        fingerprint,
        {"steps": 1, "purpose": "smoke only"},
        backbone=SMOKE_BACKBONE,
        tasks=tasks,
    )
    router, _ = load_router(output / "router", fingerprint, backbone=SMOKE_BACKBONE, tasks=tasks)
    latent, trace = denoise(
        model,
        scheduler,
        batch["lr"],
        batch["image"],
        text,
        pooled,
        router,
        steps=3,
        seed=42,
        device="cpu",
        dtype=torch.float32,
        tasks=tasks,
    )
    if not torch.isfinite(latent).all():
        raise AssertionError("Nonfinite sampling result")
    report = {
        "status": "passed",
        "purpose": "CPU contract validation only; not pretrained SR quality",
        "backbone": SMOKE_BACKBONE,
        "cuda_measured": False,
        "expert_bank_frozen": frozen,
        "router": router.specification(),
        "tasks": list(tasks),
        "router_parameters": sum(p.numel() for p in router.parameters()),
        "losses": losses,
        "output_latent_shape": list(latent.shape),
        "routing": trace,
        "seconds": time.monotonic() - timer,
    }
    write_json(output / "smoke.json", report)
    return report
