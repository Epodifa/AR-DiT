"""Command line entry points; heavy imports occur only for the selected operation."""

import argparse
import json
import sys
from pathlib import Path

from .config import PROFILES, get_profile
from .router import ARCHITECTURES, DEFAULT_ARCHITECTURE, MODES
from .tasks import AVAILABLE_TASKS, PHOTO_TASKS


def parser():
    root = argparse.ArgumentParser(
        description="AoE-DiT: frozen task experts and image+timestep parameter mixing"
    )
    sub = root.add_subparsers(dest="command", required=True)
    sub.add_parser("profiles", help="Print the 32 GB and 80 GB experiment profiles")
    fetch = sub.add_parser("fetch", help="Download pinned public DiT4SR and access-approved SD3.5 components")
    fetch.add_argument("--assets", default="assets")
    fetch.add_argument("--component", choices=("all", "dit", "base"), default="all")
    verify = sub.add_parser("verify-assets")
    verify.add_argument("--assets", default="assets")
    smoke = sub.add_parser("smoke", help="Run CPU contracts on a small real DiT4SR architecture")
    smoke.add_argument("--output", default="runs/smoke")

    def router_option(command, default=DEFAULT_ARCHITECTURE):
        command.add_argument(
            "--router-architecture",
            choices=ARCHITECTURES,
            default=default,
            help="residual: 1.33M parameters in both mode; small: legacy 63K baseline. "
            "New training defaults to residual; resume follows the saved architecture when omitted.",
        )

    router_option(smoke)

    def tasks_option(command):
        command.add_argument(
            "--tasks",
            nargs="+",
            choices=AVAILABLE_TASKS,
            help="Ordered expert tasks. New data/smoke default to all seven photo tasks; "
            "training and inference follow dataset/bank metadata.",
        )

    tasks_option(smoke)

    def common(name, help_text):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--profile", choices=tuple(PROFILES), default="32gb")
        command.add_argument("--assets", default="assets")
        command.add_argument("--device", default="cuda")
        command.add_argument("--rank", type=int)
        command.add_argument("--hr-size", type=int)
        command.add_argument("--scale", type=int)
        command.add_argument("--microbatch", type=int)
        command.add_argument("--accumulation", type=int)
        command.add_argument("--denoise-steps", type=int)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--output", required=True)
        return command

    prepare = common("prepare", "Create reproducible task-specific latent caches from HR images")
    prepare.set_defaults(device="cpu")
    prepare.add_argument("--images", required=True)
    prepare.add_argument("--variants", type=int, default=1)
    tasks_option(prepare)
    validation = common("make-eval", "Make held-out LR/HR pairs for each task and mixed degradation")
    validation.add_argument("--images", required=True)
    validation.add_argument("--variants", type=int, default=1)
    tasks_option(validation)
    check = common("preflight", "Measure full-size CUDA forward/backward/Adam updates for both stages")
    check.add_argument("--bank")
    check.add_argument("--updates", type=int, default=3)
    router_option(check)
    tasks_option(check)
    for name in ("train-expert", "train-router"):
        train = common(name, "Train a task LoRA" if name == "train-expert" else "Train a frozen-bank router")
        train.add_argument("--cache", required=True)
        train.add_argument("--steps", type=int, required=True)
        train.add_argument("--lr", type=float)
        train.add_argument("--objective", choices=("velocity", "reconstruction"), default="velocity")
        train.add_argument("--resume")
        train.add_argument("--save-every", type=int, default=1000)
        train.add_argument("--text")
        tasks_option(train)
        if name == "train-expert":
            train.add_argument("--task", choices=AVAILABLE_TASKS, required=True)
        else:
            train.add_argument("--bank", required=True)
            train.add_argument("--mode", choices=MODES, default="both")
            router_option(train, default=None)
    infer = common("infer", "Restore one image using bounded square tiles")
    infer.add_argument("--input", required=True)
    infer.add_argument("--bank", required=True)
    infer.add_argument("--router")
    infer.add_argument("--text")
    infer.add_argument("--overlap", type=int, help="HR pixel overlap; defaults to min(64, tile/4)")
    infer.add_argument(
        "--policy", choices=("learned", "argmax", "uniform", "base", *AVAILABLE_TASKS), default="learned"
    )
    evaluate = common("evaluate", "Report PSNR, SSIM, optional LPIPS and saved routing per task")
    evaluate.add_argument("--eval-set", required=True)
    evaluate.add_argument("--bank", required=True)
    evaluate.add_argument("--router")
    evaluate.add_argument("--train-cache")
    evaluate.add_argument("--lpips", action="store_true")
    evaluate.add_argument("--overlap", type=int, help="HR pixel overlap; defaults to min(64, tile/4)")
    evaluate.add_argument(
        "--policy", choices=("learned", "argmax", "uniform", "base", *AVAILABLE_TASKS), default="learned"
    )
    run = common(
        "experiment", "Run preflight, selected experts, four router ablations and evaluation sequentially"
    )
    run.add_argument("--train-cache", required=True)
    run.add_argument("--eval-set", required=True)
    run.add_argument("--expert-steps", type=int, default=2000)
    run.add_argument("--router-steps", type=int, default=1000)
    run.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    run.add_argument("--import-bank", help="Optional already-trained compatible bank with manifests")
    run.add_argument("--lpips", action="store_true")
    router_option(run)
    tasks_option(run)
    return root


def dispatch(args):
    if args.command == "profiles":
        return {name: profile.to_dict() for name, profile in PROFILES.items()}
    if args.command in ("fetch", "verify-assets"):
        from .assets import fetch_assets, verify_assets

        return (
            fetch_assets(args.assets, args.component)
            if args.command == "fetch"
            else verify_assets(args.assets)
        )
    if args.command == "smoke":
        from .smoke import smoke

        return smoke(
            args.output, router_architecture=args.router_architecture, tasks=args.tasks or PHOTO_TASKS
        )
    profile = get_profile(
        args.profile,
        rank=args.rank,
        hr_size=args.hr_size,
        scale=args.scale,
        microbatch=args.microbatch,
        accumulation=args.accumulation,
        steps=args.denoise_steps,
    )
    if args.command == "prepare":
        from .data import prepare_cache

        manifest = prepare_cache(
            args.images,
            args.output,
            args.assets,
            profile,
            args.variants,
            args.seed,
            args.device,
            tasks=args.tasks or PHOTO_TASKS,
        )
        return {"output": str(Path(args.output).resolve()), "records": len(manifest["records"])}
    if args.command == "make-eval":
        from .evaluation import make_eval_set

        manifest = make_eval_set(
            args.images, args.output, profile, args.variants, args.seed, tasks=args.tasks or PHOTO_TASKS
        )
        return {"output": str(Path(args.output).resolve()), "pairs": len(manifest["records"])}
    if args.command == "preflight":
        from .preflight import preflight

        return preflight(
            args.assets,
            args.output,
            profile,
            args.bank,
            args.updates,
            args.device,
            args.seed,
            router_architecture=args.router_architecture,
            tasks=args.tasks,
        )
    if args.command.startswith("train-"):
        from .training import run_training

        return run_training(
            args.assets,
            args.cache,
            args.output,
            profile,
            args.steps,
            task=getattr(args, "task", None),
            bank_dir=getattr(args, "bank", None),
            mode=getattr(args, "mode", "both"),
            learning_rate=args.lr,
            seed=args.seed,
            objective=args.objective,
            save_every=args.save_every,
            resume=args.resume,
            device=args.device,
            text_path=args.text,
            router_architecture=getattr(args, "router_architecture", None),
            tasks=args.tasks,
        )
    if args.command == "infer":
        from .inference import restore_file

        return restore_file(
            args.assets,
            args.bank,
            args.router,
            profile,
            args.input,
            args.output,
            args.device,
            args.seed,
            args.overlap,
            args.policy,
            args.text,
        )
    if args.command == "evaluate":
        from .evaluation import evaluate

        return evaluate(
            args.assets,
            args.bank,
            args.router,
            profile,
            args.eval_set,
            args.output,
            args.policy,
            args.seed,
            args.overlap,
            args.device,
            args.train_cache,
            args.lpips,
        )
    if args.command == "experiment":
        from .experiment import experiment

        return experiment(
            args.assets,
            args.train_cache,
            args.eval_set,
            args.output,
            profile,
            args.expert_steps,
            args.router_steps,
            args.seed,
            args.modes,
            args.device,
            args.lpips,
            imported_bank=args.import_bank,
            router_architecture=args.router_architecture,
            tasks=args.tasks,
        )
    raise ValueError(f"Unknown command: {args.command}")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as error:
        if type(error).__name__ == "GatedRepoError":
            print(
                "SD3.5 access is required: accept the model terms on Hugging Face and run `hf auth login`, "
                "then retry `aoe-dit fetch --component base`. Never put your token in a command argument.",
                file=sys.stderr,
            )
        else:
            print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
