"""Exercise failure reporting before training or inference can start."""

import json

import pytest
import torch

from aoe_dit import data, evaluation, inference, training
from aoe_dit.checkpoints import write_json
from aoe_dit.config import BASE_REPO, BASE_REVISION, get_profile


@pytest.mark.parametrize("operation", ["prepare", "train", "infer", "evaluate"])
@pytest.mark.parametrize("failure", ["no_cuda", "load_oom"])
def test_initialization_failure_keeps_memory_report(tmp_path, monkeypatch, operation, failure):
    profile = get_profile("32gb")
    device = "cuda" if failure == "no_cuda" else "cpu"
    expected = "CUDA is unavailable" if failure == "no_cuda" else "simulated model-load OOM"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def fail_load(*args):
        raise torch.cuda.OutOfMemoryError("simulated model-load OOM")

    monkeypatch.setattr(training, "load_transformer", fail_load)
    monkeypatch.setattr(inference, "load_transformer", fail_load)
    monkeypatch.setattr(data, "load_vae", fail_load)
    cache, eval_set, output = tmp_path / "cache", tmp_path / "eval", tmp_path / "output"
    write_json(
        cache / "manifest.json",
        {
            "format": "aoe-latents-v1",
            "vae": f"{BASE_REPO}@{BASE_REVISION}",
            "hr_size": 512,
            "scale": 4,
            "records": [{"file": "unused.safetensors", "task": "noise"}],
        },
    )
    write_json(eval_set / "manifest.json", {"format": "aoe-eval-v1", "scale": 4, "records": []})
    with pytest.raises(RuntimeError, match=expected):
        if operation == "prepare":
            data.prepare_cache(tmp_path / "images", output, tmp_path, profile, device=device)
        elif operation == "train":
            training.run_training(tmp_path, cache, output, profile, steps=1, task="noise", device=device)
        elif operation == "infer":
            inference.restore_file(
                tmp_path,
                None,
                None,
                profile,
                tmp_path / "input.png",
                output / "image.png",
                device=device,
                policy="base",
            )
        else:
            evaluation.evaluate(tmp_path, None, None, profile, eval_set, output, device=device, policy="base")

    report_path = output / ("image.memory.json" if operation == "infer" else "memory.json")
    report = json.loads(report_path.read_text())
    assert report["status"] == "failed"
    assert expected in report["error"]
    assert report["profile"]["budget_gb"] == 32
    assert report["cuda_measured"] is False
