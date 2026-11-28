"""Download only compatible, pinned upstream artifacts; never execute remote model code."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .checkpoints import sha256, write_json
from .config import BASE_REPO, BASE_REVISION, DIT_REPO, DIT_REVISION, SOURCE_REVISION


def fetch_assets(folder, component="all"):
    from huggingface_hub import snapshot_download

    folder = Path(folder)
    if component in ("all", "dit"):
        snapshot_download(
            DIT_REPO,
            revision=DIT_REVISION,
            local_dir=folder / "dit4sr",
            allow_patterns=[
                "dit4sr_q/transformer/*",
                "NULL_prompt_embeds.pt",
                "NULL_pooled_prompt_embeds.pt",
            ],
        )
        # Safe, weights-only loading of the two upstream tensors, then local safetensors.
        embeddings = {}
        for key, filename in (("text", "NULL_prompt_embeds.pt"), ("pooled", "NULL_pooled_prompt_embeds.pt")):
            value = torch.load(folder / "dit4sr" / filename, weights_only=True, map_location="cpu")
            if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid upstream prompt tensor: {filename}")
            expected_ndim = 3 if key == "text" else 2
            if value.ndim == expected_ndim - 1:
                value = value.unsqueeze(0)
            embeddings[key] = value.float().contiguous()
        validate_text(embeddings)
        save_file(embeddings, str(folder / "null_prompt.safetensors"))
        write_json(
            folder / "dit_provenance.json",
            {
                "repo": DIT_REPO,
                "revision": DIT_REVISION,
                "source_revision": SOURCE_REVISION,
                "transformer_sha256": sha256(
                    folder / "dit4sr/dit4sr_q/transformer/diffusion_pytorch_model.safetensors"
                ),
                "text_sha256": sha256(folder / "null_prompt.safetensors"),
            },
        )
    if component in ("all", "base"):
        snapshot_download(
            BASE_REPO,
            revision=BASE_REVISION,
            local_dir=folder / "base",
            allow_patterns=["vae/config.json", "vae/diffusion_pytorch_model.safetensors", "scheduler/*"],
        )
        files = (
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "scheduler/scheduler_config.json",
        )
        write_json(
            folder / "base_provenance.json",
            {
                "repo": BASE_REPO,
                "revision": BASE_REVISION,
                "sha256": {name: sha256(folder / "base" / name) for name in files},
            },
        )
    return str(folder.resolve())


def validate_text(tensors, joint_dim=4096, pooled_dim=2048):
    text, pooled = tensors["text"], tensors["pooled"]
    if text.ndim != 3 or text.shape[0] != 1 or text.shape[-1] != joint_dim:
        raise ValueError(f"Expected text shape [1, tokens, {joint_dim}]")
    if pooled.shape != (1, pooled_dim):
        raise ValueError(f"Expected pooled shape [1, {pooled_dim}]")
    if not all(torch.isfinite(x).all() for x in (text, pooled)):
        raise ValueError("Nonfinite prompt embeddings")
    return text, pooled


def load_text(assets, path=None):
    location = Path(path) if path else Path(assets) / "null_prompt.safetensors"
    return validate_text(load_file(str(location)))


def verify_assets(folder):
    folder = Path(folder)
    provenance = json.loads((folder / "dit_provenance.json").read_text())
    if provenance["revision"] != DIT_REVISION or provenance["source_revision"] != SOURCE_REVISION:
        raise ValueError("Unexpected DiT4SR revision")
    weight = folder / "dit4sr/dit4sr_q/transformer/diffusion_pytorch_model.safetensors"
    if sha256(weight) != provenance["transformer_sha256"]:
        raise ValueError("Pretrained transformer checksum mismatch")
    if sha256(folder / "null_prompt.safetensors") != provenance["text_sha256"]:
        raise ValueError("Prompt checksum mismatch")
    base = json.loads((folder / "base_provenance.json").read_text())
    if base["repo"] != BASE_REPO or base["revision"] != BASE_REVISION:
        raise ValueError("Unexpected VAE/scheduler revision")
    for name, expected in base["sha256"].items():
        if sha256(folder / "base" / name) != expected:
            raise ValueError(f"Base component checksum mismatch: {name}")
    return {"dit": provenance, "base": base}
