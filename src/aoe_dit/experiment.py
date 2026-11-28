"""One command for sequential experts, frozen-bank ablations and held-out evaluation."""

import gc
import json
import shutil
from pathlib import Path

import torch

from .checkpoints import write_json
from .data import assert_disjoint
from .evaluation import evaluate
from .mixing import TASKS
from .preflight import preflight
from .router import DEFAULT_ARCHITECTURE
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
):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new experiment directory")
    train = json.loads((Path(train_cache) / "manifest.json").read_text())
    validation = json.loads((Path(eval_set) / "manifest.json").read_text())
    assert_disjoint(train, validation)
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
        },
    )
    preflight(
        assets,
        output / "preflight.json",
        profile,
        bank_dir=imported_bank,
        device=device,
        router_architecture=router_architecture,
    )
    release_device()
    bank = output / "bank"
    if imported_bank:
        # Actual compatibility/freeze checks occur in each training/evaluation loader.
        shutil.copytree(imported_bank, bank, ignore=shutil.ignore_patterns("optimizer.pt"))
    else:
        for task in TASKS:
            checkpoint = run_training(
                assets,
                train_cache,
                output / "experts" / task,
                profile,
                steps=expert_steps,
                task=task,
                seed=seed,
                device=device,
            )
            shutil.copytree(checkpoint, bank / task, ignore=shutil.ignore_patterns("optimizer.pt"))
            release_device()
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
        )
        release_device()
    reports = {}
    # Identical seeds, input pairs, denoising steps and expert bank across every comparison.
    for policy in ("base", "noise", "blur", "jpeg", "uniform"):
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
            "results": reports,
            "status": "complete",
        },
    )
    return reports
