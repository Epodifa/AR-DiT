"""Paired restoration evaluation with per-task results and saved routing trajectories."""

import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .checkpoints import sha256, write_json
from .data import assert_disjoint, crop_hr, degrade, image_tensor, images_in, read_image
from .inference import Restorer
from .memory import memory_run
from .tasks import PHOTO_TASKS, validate_tasks


def make_eval_set(source, output, profile, variants=1, seed=10000, tasks=PHOTO_TASKS):
    tasks = validate_tasks(tasks)
    if variants < 1:
        raise ValueError("variants must be positive")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new evaluation dataset directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "hr").mkdir()
    (output / "lr").mkdir()
    records, sources = [], {}
    for index, path in enumerate(images_in(source)):
        sources[str(path.resolve())] = sha256(path)
        original = read_image(path)
        for variant in range(variants):
            item_seed = seed + (index * variants + variant) * max(7, len(tasks) + 2)
            hr = crop_hr(original, profile.hr_size, item_seed)
            reference = f"hr/{index:06d}-{variant:03d}.png"
            hr.save(output / reference)
            for task_index, task in enumerate((*tasks, "mixed")):
                lr, info = degrade(hr, task, profile.scale, item_seed + task_index + 1, tasks=tasks)
                input_name = f"lr/{index:06d}-{variant:03d}-{task}.png"
                lr.save(output / input_name)
                records.append(
                    {"input": input_name, "reference": reference, "task": task, "degradation": info}
                )
    manifest = {
        "format": "aoe-eval-v1",
        "tasks": list(tasks),
        "scale": profile.scale,
        "hr_size": profile.hr_size,
        "sources": sources,
        "seed": seed,
        "records": records,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def metrics(prediction, reference):
    if prediction.shape != reference.shape or prediction.ndim != 3 or prediction.shape[0] != 3:
        raise ValueError("Metrics require equal-sized RGB [3,H,W] tensors")
    x, y = prediction.double().unsqueeze(0), reference.double().unsqueeze(0)
    error = float((x - y).square().mean())
    psnr = -10 * math.log10(error) if error else float("inf")
    size = min(11, x.shape[-1], x.shape[-2])
    if size % 2 == 0:
        size -= 1
    coord = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
    kernel = (-coord.square() / (2 * 1.5**2)).exp()
    kernel /= kernel.sum()
    kernel = (kernel[:, None] * kernel[None, :]).expand(3, 1, size, size).contiguous()

    def average(value):
        return F.conv2d(value, kernel, groups=3)

    mu_x, mu_y = average(x), average(y)
    var_x, var_y = average(x * x) - mu_x * mu_x, average(y * y) - mu_y * mu_y
    covariance = average(x * y) - mu_x * mu_y
    ssim = (
        (2 * mu_x * mu_y + 0.01**2)
        * (2 * covariance + 0.03**2)
        / ((mu_x.square() + mu_y.square() + 0.01**2) * (var_x + var_y + 0.03**2))
    ).mean()
    return {"psnr_rgb": psnr, "ssim_rgb": float(ssim)}


def aggregate(records):
    result = {}
    for task in ("all", *dict.fromkeys(record["task"] for record in records)):
        rows = [r for r in records if task == "all" or r["task"] == task]
        if rows:
            names = ["psnr_rgb", "ssim_rgb", "seconds"] + (["lpips"] if "lpips" in rows[0] else [])
            result[task] = {name: sum(r[name] for r in rows) / len(rows) for name in names}
            result[task]["count"] = len(rows)
    return result


def evaluate(
    assets,
    bank_dir,
    router_dir,
    profile,
    eval_set,
    output,
    policy="learned",
    seed=42,
    overlap=None,
    device="cuda",
    train_cache=None,
    with_lpips=False,
):
    folder, output = Path(eval_set), Path(output)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["format"] != "aoe-eval-v1" or manifest["scale"] != profile.scale:
        raise ValueError("Evaluation dataset format or upscale factor mismatch")
    if train_cache:
        assert_disjoint(json.loads((Path(train_cache) / "manifest.json").read_text()), manifest)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new evaluation output directory")
    output.mkdir(parents=True, exist_ok=True)
    lpips_model = None
    if with_lpips:
        import lpips

        lpips_model = lpips.LPIPS(net="alex").eval().requires_grad_(False)
    results = []
    with memory_run(profile, device, output / "memory.json") as guard:
        restorer = Restorer(assets, bank_dir, router_dir, profile, device, policy=policy, guard=guard)
        for index, record in enumerate(manifest["records"]):
            start = time.monotonic()
            prediction, trace = restorer.restore(read_image(folder / record["input"]), seed + index, overlap)
            seconds = time.monotonic() - start
            reference = image_tensor(read_image(folder / record["reference"]))
            prediction.save(output / f"{index:06d}-{record['task']}.png")
            tensors = image_tensor(prediction)
            result = {
                "index": index,
                "task": record["task"],
                "seconds": seconds,
                **metrics(tensors, reference),
            }
            if lpips_model:
                with torch.no_grad():
                    result["lpips"] = float(
                        lpips_model(tensors.unsqueeze(0) * 2 - 1, reference.unsqueeze(0) * 2 - 1)
                    )
            results.append(result)
            write_json(output / f"{index:06d}.routing.json", {"tasks": list(restorer.tasks), "tiles": trace})
            print(json.dumps(result), flush=True)
    report = {
        "policy": policy,
        "tasks": list(restorer.tasks),
        "seed": seed,
        "profile": profile.to_dict(),
        "metrics": "RGB [0,1], no border crop; SSIM Gaussian 11x11 sigma1.5 valid window",
        "caption_conditioning": "upstream null prompt",
        "cfg_scale": 1,
        "eval_manifest_sha256": sha256(folder / "manifest.json"),
        "train_overlap_checked": train_cache is not None,
        "summary": aggregate(results),
        "images": results,
    }
    write_json(output / "metrics.json", report)
    return report
