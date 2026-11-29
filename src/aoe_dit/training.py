"""Two-stage training: one task LoRA at a time, then router over a frozen bank."""

import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .assets import load_text
from .backend import load_scheduler, load_transformer, predict_velocity
from .checkpoints import (
    bank_fingerprint,
    bank_tasks,
    load_bank,
    load_expert,
    load_router,
    save_expert,
    save_router,
    sha256,
    write_json,
)
from .config import BACKBONE_ID
from .data import LatentCache
from .memory import autocast_context, memory_run
from .mixing import ExpertBank
from .router import DEFAULT_ARCHITECTURE, Router
from .tasks import validate_tasks


def sample_flow(clean, scheduler, generator):
    """Use scheduler training timesteps and their corresponding sigmas (never loop index)."""
    count = scheduler.config.num_train_timesteps
    indices = torch.randint(count, (clean.shape[0],), generator=generator)
    sigma = scheduler.sigmas[indices].to(clean.device, torch.float32).reshape(-1, 1, 1, 1)
    time_ids = scheduler.timesteps[indices].to(clean.device)
    noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(clean.device)
    clean = clean.float()
    return (1 - sigma) * clean + sigma * noise, noise - clean, time_ids, sigma


def flow_loss(prediction, target, noisy, clean, sigma, objective="velocity"):
    if objective == "velocity":
        return F.mse_loss(prediction.float(), target.float())
    if objective == "reconstruction":
        return F.mse_loss(noisy.float() - sigma * prediction.float(), clean.float())
    raise ValueError("objective must be velocity or reconstruction")


def train_update(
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
    seed,
    task=None,
    objective="velocity",
    guard=None,
):
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for microstep, batch in enumerate(batches):
        generator = torch.Generator().manual_seed(seed + microstep)
        clean = batch["hr"].to(device, dtype=torch.float32)
        lr = batch["lr"].to(device, dtype=dtype)
        image = batch["image"].to(device, dtype=torch.float32)
        noisy, target, time_ids, sigma = sample_flow(clean, scheduler, generator)
        with autocast_context(device, dtype):
            if task is not None:
                alpha = F.one_hot(
                    torch.full((clean.shape[0],), bank.tasks.index(task), device=device), len(bank.tasks)
                ).float()
            else:
                alpha = router(image, time_ids / scheduler.config.num_train_timesteps)
            prediction = predict_velocity(model, noisy.to(dtype), lr, time_ids, text, pooled, alpha)
            loss = flow_loss(prediction, target, noisy, clean, sigma, objective) / len(batches)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss; no optimizer step performed")
        loss.backward()
        losses.append(float(loss.detach()))
        if guard:
            guard.sample("backward")
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite gradients")
    optimizer.step()
    if guard:
        guard.sample("optimizer_step")
    return sum(losses)


def run_training(
    assets,
    cache,
    output,
    profile,
    steps,
    task=None,
    bank_dir=None,
    mode="both",
    learning_rate=None,
    seed=42,
    objective="velocity",
    save_every=1000,
    resume=None,
    device="cuda",
    text_path=None,
    router_architecture=None,
    tasks=None,
):
    if steps < 1 or save_every < 1:
        raise ValueError("steps and save_every must be positive")
    if task is None and bank_dir is None:
        raise ValueError("Router training requires --bank containing the selected trained experts")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory; --resume reads a prior checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    with memory_run(profile, device, output / "memory.json") as guard:
        torch.manual_seed(seed)
        device = guard.device
        dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        if task is None:
            saved_tasks = bank_tasks(bank_dir)
            if tasks is not None and validate_tasks(tasks) != saved_tasks:
                raise ValueError("Selected tasks differ from the bank task order")
            tasks = saved_tasks
        dataset = LatentCache(cache, task=task, hr_size=profile.hr_size, scale=profile.scale, tasks=tasks)
        tasks = dataset.tasks
        model = load_transformer(assets, device, dtype)
        bank = ExpertBank(model, profile.rank, tasks=tasks)
        if profile.checkpointing:
            bank.enable_checkpointing()
        scheduler = load_scheduler(assets)
        text, pooled = load_text(assets, text_path)
        text, pooled = text.to(device, dtype), pooled.to(device, dtype)
        fingerprint = None
        start_step = 0
        router = None
        if task:
            if resume:
                previous = load_expert(bank, task, resume)
                start_step = previous["training"]["steps"]
            parameters = bank.train_expert(task)
        else:
            load_bank(bank, bank_dir)
            fingerprint = bank_fingerprint(bank_dir)
            if resume:
                router, previous = load_router(resume, fingerprint, tasks=tasks)
                if router.mode != mode:
                    raise ValueError("Resume router mode differs from --mode")
                if router_architecture is not None and router.architecture != router_architecture:
                    raise ValueError("Resume router architecture differs from --router-architecture")
                start_step = previous["training"]["steps"]
            else:
                router = Router(
                    experts=len(tasks), mode=mode, architecture=router_architecture or DEFAULT_ARCHITECTURE
                )
            router = router.to(device).train()
            parameters = list(router.parameters())
        learning_rate = learning_rate or (1e-4 if task else 3e-4)
        optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.01, foreach=False)
        cache_digest = sha256(Path(cache) / "manifest.json")
        text_digest = sha256(text_path or Path(assets) / "null_prompt.safetensors")
        training = {
            "seed": seed,
            "objective": objective,
            "profile": profile.to_dict(),
            "cache_manifest_sha256": cache_digest,
            "text_sha256": text_digest,
            "learning_rate": learning_rate,
            "backbone": BACKBONE_ID,
        }
        if resume:
            for key in (
                "seed",
                "objective",
                "profile",
                "cache_manifest_sha256",
                "text_sha256",
                "learning_rate",
            ):
                if previous["training"].get(key) != training[key]:
                    raise ValueError(f"Resume training configuration mismatch: {key}")
            optimizer.load_state_dict(
                torch.load(Path(resume) / "optimizer.pt", map_location=device, weights_only=True)
            )
        if steps <= start_step:
            raise ValueError("--steps is total target steps and must exceed resume step")
        write_json(
            output / "run.json",
            {
                **training,
                "steps": steps,
                "task": task,
                "mode": mode,
                "router": router.specification() if router is not None else None,
                "tasks": list(tasks),
                "trainable_parameters": sum(p.numel() for p in parameters),
            },
        )
        guard.sample("loaded")
        timer = time.monotonic()
        with (output / "loss.jsonl").open("w") as log:
            for step in range(start_step, steps):
                batch_generator = torch.Generator().manual_seed(seed + step * profile.accumulation * 2)
                batches = [
                    dataset.batch(profile.microbatch, batch_generator) for _ in range(profile.accumulation)
                ]
                loss = train_update(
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
                    seed=seed + step * profile.accumulation * 2 + 1,
                    task=task,
                    objective=objective,
                    guard=guard,
                )
                record = {"step": step + 1, "loss": loss, "seconds": time.monotonic() - timer}
                log.write(json.dumps(record) + "\n")
                log.flush()
                if step == start_step or (step + 1) % 10 == 0 or step + 1 == steps:
                    print(json.dumps(record), flush=True)
                if (step + 1) % save_every == 0 or step + 1 == steps:
                    checkpoint = output / f"checkpoint-{step + 1:07d}"
                    metadata = {**training, "steps": step + 1}
                    if task:
                        save_expert(bank, task, checkpoint, metadata)
                    else:
                        # Freeze invariant also checked by tests, and bank bytes bound to router metadata.
                        if any(p.requires_grad or p.grad is not None for p in model.parameters()):
                            raise RuntimeError("Frozen bank invariant violated")
                        save_router(router, checkpoint, fingerprint, metadata, tasks=tasks)
                    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
                    write_json(output / "latest.json", {"checkpoint": checkpoint.name})
        return str(checkpoint.resolve())
