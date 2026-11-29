"""One command for sequential experts, frozen-bank ablations and held-out evaluation."""

import gc
import json
import shutil
from pathlib import Path

import torch

from .checkpoints import bank_tasks, save_bank_manifest, write_json
from .data import assert_disjoint
from .evaluation import evaluate
from .preflight import preflight
from .router import DEFAULT_ARCHITECTURE
from .tasks import dataset_tasks, validate_tasks
from .training import run_training


def release_device():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def experiment(
    assets,
    train_cache,
    eval_set,
    output,
    profile,
    expert_steps=2000,
    router_steps=1000,
    seed=42,
    modes=("constant", "time", "input", "both"),
    device="cuda",
    with_lpips=False,
    imported_bank=None,
    router_architecture=DEFAULT_ARCHITECTURE,
    tasks=None,
):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new experiment directory")
    train = json.loads((Path(train_cache) / "manifest.json").read_text())
    validation = json.loads((Path(eval_set) / "manifest.json").read_text())
    assert_disjoint(train, validation)
    tasks = validate_tasks(tasks) if tasks is not None else dataset_tasks(train)
    if not set(tasks).issubset(dataset_tasks(train)) or not set(tasks).issubset(dataset_tasks(validation)):
        raise ValueError("Training/evaluation data must cover the selected tasks; prepare matching datasets")
    imported_tasks = bank_tasks(imported_bank) if imported_bank is not None else ()
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "experiment.json",
        {
            "profile": profile.to_dict(),
            "seed": seed,
            "expert_steps": expert_steps,
            "router_steps": router_steps,
            "modes": list(modes),
            "router_architecture": router_architecture,
            "tasks": list(tasks),
            "reused_experts": [task for task in tasks if task in imported_tasks],
        },
    )
    preflight(
        assets,
        output / "preflight.json",
        profile,
        bank_dir=imported_bank,
        device=device,
        router_architecture=router_architecture,
        tasks=tasks,
    )
    release_device()
    bank = output / "bank"
    for task in tasks:
        if task in imported_tasks:
            # Preflight checks identity/rank/targets/checksums before reuse.
            checkpoint = Path(imported_bank) / task
        else:
            checkpoint = run_training(
                assets,
                train_cache,
                output / "experts" / task,
                profile,
                steps=expert_steps,
                task=task,
                seed=seed,
                device=device,
                tasks=tasks,
            )
        shutil.copytree(checkpoint, bank / task, ignore=shutil.ignore_patterns("optimizer.pt"))
        release_device()
    save_bank_manifest(bank, tasks)
    routers = {}
    for mode in modes:
        routers[mode] = run_training(
            assets,
            train_cache,
            output / "routers" / mode,
            profile,
            steps=router_steps,
            bank_dir=bank,
            mode=mode,
            router_architecture=router_architecture,
            seed=seed,
            device=device,
            tasks=tasks,
        )
        release_device()
    reports = {}
    # Identical seeds, input pairs, denoising steps and expert bank across every comparison.
    for policy in ("base", *tasks, "uniform"):
        report = evaluate(
            assets,
            bank,
            None,
            profile,
            eval_set,
            output / "evaluation" / policy,
            policy=policy,
            seed=seed,
            device=device,
            train_cache=train_cache,
            with_lpips=with_lpips,
        )
        reports[policy] = report["summary"]
        release_device()
    for mode, router in routers.items():
        report = evaluate(
            assets,
            bank,
            router,
            profile,
            eval_set,
            output / "evaluation" / mode,
            seed=seed,
            device=device,
            train_cache=train_cache,
            with_lpips=with_lpips,
        )
        reports[mode] = report["summary"]
        release_device()
    write_json(
        output / "comparison.json",
        {
            "profile": profile.to_dict(),
            "seed": seed,
            "router_architecture": router_architecture,
            "tasks": list(tasks),
            "results": reports,
            "status": "complete",
        },
    )
    return reports
