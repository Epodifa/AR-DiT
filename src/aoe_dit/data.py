"""Reproducible task degradations, latent caches and square tile geometry."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from .backend import encode_image, load_vae
from .checkpoints import sha256, write_json
from .config import BASE_REPO, BASE_REVISION
from .memory import memory_run
from .tasks import AVAILABLE_TASKS, LEGACY_TASKS, PHOTO_TASKS, dataset_tasks, validate_tasks

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
CACHE_VERSION = "aoe-latents-v1"


def images_in(folder):
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"No images found in {folder}")
    return paths


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1) / 255


def tensor_image(tensor):
    array = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray(np.rint(array * 255).astype(np.uint8))


def crop_hr(image, size, seed):
    if min(image.size) < size:
        raise ValueError(f"HR source {image.size} is smaller than requested crop {size}")
    rng = np.random.default_rng(seed)
    left = int(rng.integers(0, image.width - size + 1))
    top = int(rng.integers(0, image.height - size + 1))
    return image.crop((left, top, left + size, top + size))


def blur_kernel(image, kernel):
    """Apply a normalized optical blur without darkening the image borders."""
    weights = torch.from_numpy(kernel.astype(np.float32))
    weights = (weights / weights.sum()).expand(3, 1, *weights.shape).contiguous()
    radius = kernel.shape[0] // 2
    padded = F.pad(image_tensor(image).unsqueeze(0), (radius,) * 4, mode="replicate")
    # https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.conv2d.html
    return tensor_image(F.conv2d(padded, weights, groups=3)[0])


def mixed_components(tasks, rng):
    if tasks == LEGACY_TASKS:
        return tasks  # Preserve the original blur -> downsample -> noise -> JPEG recipe.
    blurs = {"blur", "motion", "defocus"}
    maximum = min(3, len(set(tasks) - blurs) + bool(set(tasks) & blurs))
    count = int(rng.integers(2, maximum + 1)) if maximum > 1 else 1
    selected = []
    for task in rng.permutation(tasks):
        task = str(task)
        if task in blurs and blurs.intersection(selected):
            continue
        selected.append(task)
        if len(selected) == count:
            break
    return tuple(t for t in tasks if t in selected)


def degrade(image, task, scale=4, seed=0, tasks=LEGACY_TASKS):
    if task not in (*AVAILABLE_TASKS, "mixed") or scale < 1 or min(image.size) < scale:
        raise ValueError("Unknown degradation task or invalid scale")
    tasks = validate_tasks(tasks)
    rng = np.random.default_rng(seed)
    components = mixed_components(tasks, rng) if task == "mixed" else (task,)
    info = {"task": task, "seed": seed, "scale": scale, "components": list(components)}
    if "blur" in components:
        info["blur_radius_hr"] = radius = float(rng.uniform(0.6, 3.2))
        image = image.filter(ImageFilter.GaussianBlur(radius))
    if "motion" in components:
        info["motion_length_hr"] = length = float(rng.uniform(5, 21))
        info["motion_angle_degrees"] = angle = float(rng.uniform(0, 180))
        radius = int(np.ceil(length / 2))
        y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
        theta = np.deg2rad(angle)
        along = x * np.cos(theta) + y * np.sin(theta)
        across = -x * np.sin(theta) + y * np.cos(theta)
        kernel = (np.abs(along) <= length / 2) * np.clip(1 - np.abs(across), 0, 1)
        image = blur_kernel(image, kernel)
    if "defocus" in components:
        info["defocus_radius_hr"] = radius = float(rng.uniform(2, 7))
        edge = int(np.ceil(radius))
        y, x = np.mgrid[-edge : edge + 1, -edge : edge + 1]
        image = blur_kernel(image, np.clip(radius + 0.5 - np.hypot(x, y), 0, 1))
    image = image.resize((image.width // scale, image.height // scale), Image.Resampling.BICUBIC)
    if "haze" in components:
        # Synthetic transmission field, not a depth estimate or a real-weather benchmark.
        coarse = torch.from_numpy(rng.uniform(0.2, 0.85, (1, 1, 4, 4)).astype(np.float32))
        transmission = F.interpolate(
            coarse, (image.height, image.width), mode="bilinear", align_corners=False
        )
        transmission = transmission[0, 0].numpy()[..., None]
        airlight = rng.uniform(0.75, 1.0, 3)
        info.update(
            transmission_min=float(transmission.min()),
            transmission_max=float(transmission.max()),
            airlight_rgb=airlight.tolist(),
        )
        array = np.asarray(image) / 255.0
        array = transmission * array + (1 - transmission) * airlight
        image = Image.fromarray(np.rint(array.clip(0, 1) * 255).astype(np.uint8))
    if "lowlight" in components:
        info["exposure"] = exposure = float(rng.uniform(0.15, 0.5))
        info["gamma"] = gamma = float(rng.uniform(1.3, 2.5))
        info["photon_scale"] = photons = float(rng.uniform(128, 512))
        info["read_noise_std_255"] = read_noise = float(rng.uniform(0.2, 1.5))
        # An RGB proxy for low exposure and signal-dependent noise, not a calibrated RAW model.
        array = (np.asarray(image) / 255.0) ** gamma * exposure
        array = rng.poisson(array * photons) / photons + rng.normal(0, read_noise / 255, array.shape)
        image = Image.fromarray(np.rint(array.clip(0, 1) * 255).astype(np.uint8))
    if "noise" in components:
        info["noise_std_255"] = sigma = float(rng.uniform(3, 30))
        array = np.asarray(image, dtype=np.float32) + rng.normal(0, sigma, (image.height, image.width, 3))
        image = Image.fromarray(np.rint(array.clip(0, 255)).astype(np.uint8))
    if "jpeg" in components:
        info["jpeg_quality"] = quality = int(rng.integers(15, 76))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=quality, subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            image = decoded.convert("RGB")
    return image, info


def prepare_cache(
    source, output, assets, profile, variants=1, seed=0, device="cpu", vae=None, tasks=PHOTO_TASKS
):
    tasks = validate_tasks(tasks)
    if variants < 1:
        raise ValueError("variants must be positive")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty cache output folder: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with memory_run(profile, device, output / "memory.json") as guard:
        vae = vae if vae is not None else load_vae(assets, guard.device)
        records, sources = [], {}
        for index, path in enumerate(images_in(source)):
            digest = sha256(path)
            sources[str(path.resolve())] = digest
            image = read_image(path)
            for variant in range(variants):
                item_seed = seed + (index * variants + variant) * max(7, len(tasks) + 2)
                hr = crop_hr(image, profile.hr_size, item_seed)
                z_hr = encode_image(vae, image_tensor(hr).unsqueeze(0)).cpu().half()[0]
                for task_index, task in enumerate((*tasks, "mixed")):
                    lr, info = degrade(hr, task, profile.scale, item_seed + task_index + 1, tasks=tasks)
                    expanded = lr.resize(hr.size, Image.Resampling.BICUBIC)
                    z_lr = encode_image(vae, image_tensor(expanded).unsqueeze(0)).cpu().half()[0]
                    guard.sample("cache_encode")
                    file = f"{index:06d}-{variant:03d}-{task}.safetensors"
                    save_file(
                        {
                            "hr": z_hr.contiguous(),
                            "lr": z_lr.contiguous(),
                            "image": image_tensor(lr).half().contiguous(),
                        },
                        str(output / file),
                    )
                    records.append({"file": file, "task": task, "source_sha256": digest, "degradation": info})
            print(f"Cached {index + 1} HR images / {len(records)} task examples", flush=True)
        manifest = {
            "format": CACHE_VERSION,
            "tasks": list(tasks),
            "vae": f"{BASE_REPO}@{BASE_REVISION}",
            "hr_size": profile.hr_size,
            "scale": profile.scale,
            "seed": seed,
            "variants": variants,
            "latent_encoding": "posterior_mode",
            "sources": sources,
            "records": records,
        }
        write_json(output / "manifest.json", manifest)
        return manifest


class LatentCache:
    def __init__(self, folder, task=None, hr_size=None, scale=None, tasks=None):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        if self.manifest["format"] != CACHE_VERSION:
            raise ValueError("Unrecognized latent cache format")
        if self.manifest["vae"] != f"{BASE_REPO}@{BASE_REVISION}":
            raise ValueError("VAE revision mismatch")
        for key, value in (("hr_size", hr_size), ("scale", scale)):
            if value is not None and self.manifest[key] != value:
                raise ValueError(f"Cache {key} does not match experiment")
        available = dataset_tasks(self.manifest)
        self.tasks = validate_tasks(tasks) if tasks is not None else available
        if not set(self.tasks).issubset(available):
            raise ValueError("Cache tasks do not cover the selected expert bank; prepare a matching cache")
        if task is not None and task not in self.tasks:
            raise ValueError("Training task is outside the selected expert tasks")
        self.records = []
        for record in self.manifest["records"]:
            if task is not None:
                include = record["task"] == task
            elif record["task"] == "mixed":
                components = record.get("degradation", {}).get("components", LEGACY_TASKS)
                include = set(components).issubset(self.tasks)
            else:
                include = record["task"] in self.tasks
            if include:
                self.records.append(record)
        if not self.records:
            raise ValueError("Cache contains no examples for this task")

    def __len__(self):
        return len(self.records)

    def batch(self, batch_size, generator):
        indices = torch.randint(len(self), (batch_size,), generator=generator)
        records = [load_file(str(self.folder / self.records[i]["file"])) for i in indices]
        result = {
            key: torch.stack([record[key] for record in records]).float() for key in ("hr", "lr", "image")
        }
        latent_size = self.manifest["hr_size"] // 8
        if result["hr"].shape != (batch_size, 16, latent_size, latent_size):
            raise ValueError("Corrupt/incompatible HR latent shape")
        if result["lr"].shape != result["hr"].shape:
            raise ValueError("LR/HR latent shapes differ")
        if any(not torch.isfinite(x).all() for x in result.values()):
            raise ValueError("Nonfinite cache tensor")
        return result


def assert_disjoint(train_manifest, validation_manifest):
    train_sources = set(train_manifest["sources"].values())
    validation_sources = set(validation_manifest["sources"].values())
    if train_sources & validation_sources:
        raise ValueError("Train/validation source images overlap by SHA256")


def tile_positions(height, width, size, overlap):
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile size")

    def axis(length):
        if length <= size:
            return [0]
        return sorted({*range(0, length - size + 1, size - overlap), length - size})

    return [(y, x) for y in axis(height) for x in axis(width)]


def blend_tiles(tiles, height, width, size):
    result = torch.zeros(3, max(height, size), max(width, size))
    weight_sum = torch.zeros(1, *result.shape[1:])
    # Nonzero endpoints avoid uncovered borders; normalization reproduces constant images exactly.
    window = torch.hann_window(size, periodic=False).clamp_min(0.05)
    weight = (window[:, None] * window[None, :]).unsqueeze(0)
    for y, x, tile in tiles:
        result[:, y : y + size, x : x + size] += tile.cpu().float() * weight
        weight_sum[:, y : y + size, x : x + size] += weight
    if (weight_sum[:, :height, :width] == 0).any():
        raise ValueError("Tiles do not cover output image")
    return (result / weight_sum.clamp_min(1e-12))[:, :height, :width]


def square_tiles(image, size, overlap):
    height, width = image.shape[-2:]
    padded = F.pad(image, (0, max(size - width, 0), 0, max(size - height, 0)), mode="replicate")
    return [
        (y, x, padded[:, y : y + size, x : x + size]) for y, x in tile_positions(height, width, size, overlap)
    ]
