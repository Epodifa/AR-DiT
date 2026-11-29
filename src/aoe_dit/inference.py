"""Single-denoiser parameter mixing with bounded square-tile GPU residency."""

import copy
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from .assets import load_text
from .backend import decode_latent, encode_image, load_scheduler, load_transformer, load_vae, predict_velocity
from .checkpoints import bank_fingerprint, bank_tasks, load_bank, load_router, sha256, write_json
from .data import blend_tiles, image_tensor, read_image, square_tiles, tensor_image
from .memory import MemoryGuard, autocast_context, memory_run
from .mixing import ExpertBank
from .tasks import LEGACY_TASKS, validate_tasks


def inference_schedule(scheduler, steps, device, latent_size):
    kwargs = {}
    if scheduler.config.get("use_dynamic_shifting", False):
        sequence = (latent_size // 2) ** 2
        cfg = scheduler.config
        slope = (cfg.max_shift - cfg.base_shift) / (cfg.max_image_seq_len - cfg.base_image_seq_len)
        kwargs["mu"] = cfg.base_shift + slope * (sequence - cfg.base_image_seq_len)
    scheduler.set_timesteps(steps, device=device, **kwargs)


@torch.no_grad()
def denoise(
    model,
    scheduler,
    low_resolution,
    image,
    text,
    pooled,
    router,
    steps,
    seed,
    device,
    dtype,
    policy="learned",
    guard=None,
    tasks=LEGACY_TASKS,
):
    tasks = validate_tasks(tasks)
    count = len(tasks)
    if router is not None and router.experts != count:
        raise ValueError("Router output count differs from the selected expert tasks")
    schedule = copy.deepcopy(scheduler)
    inference_schedule(schedule, steps, device, low_resolution.shape[-1])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn(low_resolution.shape, generator=generator).to(device, dtype=dtype)
    lr = low_resolution.to(device, dtype=dtype)
    image = image.to(device)
    trace = []
    with autocast_context(device, dtype):
        features = router.encode(image) if router is not None else None
        for time in schedule.timesteps:
            times = time.expand(latent.shape[0])
            normalized = times / schedule.config.num_train_timesteps
            if policy in ("learned", "argmax"):
                if router is None:
                    raise ValueError("This policy requires a trained router")
                alpha = router.coefficients(features, normalized)
                if policy == "argmax":
                    # Diagnostic only; this is NOT a separately trained hard-routing baseline.
                    alpha = F.one_hot(alpha.argmax(-1), count).float()
            elif policy == "uniform":
                alpha = torch.full((latent.shape[0], count), 1 / count, device=device)
            elif policy == "base":
                alpha = torch.zeros(latent.shape[0], count, device=device)
            elif policy in tasks:
                index = tasks.index(policy)
                alpha = F.one_hot(torch.full((latent.shape[0],), index, device=device), count).float()
            else:
                raise ValueError(f"Unknown inference policy: {policy}")
            velocity = predict_velocity(model, latent, lr, times, text, pooled, alpha)
            latent = schedule.step(velocity, time, latent, return_dict=False)[0].to(dtype)
            trace.append({"t": float(time), "alpha": alpha.float().cpu().tolist()})
            if guard:
                guard.sample("denoise")
    return latent.float().cpu(), trace


class Restorer:
    def __init__(
        self,
        assets,
        bank_dir,
        router_dir,
        profile,
        device="cuda",
        text_path=None,
        policy="learned",
        guard=None,
    ):
        self.guard = guard if guard is not None else MemoryGuard(profile, device)
        device = self.guard.device
        self.profile, self.device, self.policy = profile, device, policy
        self.dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        self.model = load_transformer(assets, device, self.dtype)
        self.tasks = bank_tasks(bank_dir) if bank_dir is not None else LEGACY_TASKS
        self.bank = None
        if policy != "base":
            self.bank = ExpertBank(self.model, profile.rank, tasks=self.tasks)
            load_bank(self.bank, bank_dir)
        self.router, self.router_metadata = (None, None)
        if policy in ("learned", "argmax"):
            if not router_dir:
                raise ValueError("Provide --router for learned/argmax inference")
            self.router, self.router_metadata = load_router(
                router_dir, bank_fingerprint(bank_dir), tasks=self.tasks
            )
            self.router.to(device).eval()
            expected_text = self.router_metadata["training"].get("text_sha256")
            if expected_text and expected_text != sha256(
                text_path or Path(assets) / "null_prompt.safetensors"
            ):
                raise ValueError("Inference text differs from the router training text")
        self.scheduler = load_scheduler(assets)
        self.text, self.pooled = (x.to(device, self.dtype) for x in load_text(assets, text_path))
        self.vae = load_vae(assets, "cpu")
        self.guard.sample("inference_loaded")

    @torch.no_grad()
    def restore(self, image, seed=42, overlap=None):
        if overlap is None:
            overlap = (min(64, self.profile.hr_size // 4) // self.profile.scale) * self.profile.scale
        if overlap % self.profile.scale:
            raise ValueError("Overlap must be divisible by upscale factor")
        width, height = image.width * self.profile.scale, image.height * self.profile.scale
        expanded = image.resize((width, height), Image.Resampling.BICUBIC)
        # CPU holds the full image; GPU only ever sees one square HR tile.
        tiles = square_tiles(image_tensor(expanded), self.profile.hr_size, overlap)
        original = image_tensor(image)
        restored, traces = [], []
        for index, (y, x, tile) in enumerate(tiles):
            z_lr = encode_image(self.vae, tile.unsqueeze(0))
            # Crop the original LR image directly: resizing the expanded tile would filter noise twice.
            low_size = self.profile.hr_size // self.profile.scale
            origin_y, origin_x = y // self.profile.scale, x // self.profile.scale
            pad_h = max(0, origin_y + low_size - original.shape[-2])
            pad_w = max(0, origin_x + low_size - original.shape[-1])
            padded_original = F.pad(original, (0, pad_w, 0, pad_h), mode="replicate")
            condition = padded_original[
                :, origin_y : origin_y + low_size, origin_x : origin_x + low_size
            ].unsqueeze(0)
            z, trace = denoise(
                self.model,
                self.scheduler,
                z_lr,
                condition,
                self.text,
                self.pooled,
                self.router,
                self.profile.steps,
                seed + index,
                self.device,
                self.dtype,
                self.policy,
                self.guard,
                tasks=self.tasks,
            )
            output = decode_latent(self.vae, z)[0]
            restored.append((y, x, output))
            traces.append({"tile": index, "y": y, "x": x, "steps": trace})
        result = blend_tiles(restored, height, width, self.profile.hr_size)
        return tensor_image(result), traces


def restore_file(
    assets,
    bank_dir,
    router_dir,
    profile,
    input_path,
    output_path,
    device="cuda",
    seed=42,
    overlap=None,
    policy="learned",
    text_path=None,
):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output image exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with memory_run(profile, device, output_path.with_suffix(".memory.json")) as guard:
        restorer = Restorer(assets, bank_dir, router_dir, profile, device, text_path, policy, guard=guard)
        result, traces = restorer.restore(read_image(input_path), seed, overlap)
        result.save(output_path)
        write_json(
            output_path.with_suffix(".routing.json"),
            {"policy": policy, "seed": seed, "tasks": list(restorer.tasks), "tiles": traces},
        )
    return str(output_path.resolve())
