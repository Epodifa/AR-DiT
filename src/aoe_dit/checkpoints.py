"""Portable safetensors experts with strict backbone and bank compatibility checks."""

import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file, save_file

from .config import BACKBONE_ID, SOURCE_REVISION
from .mixing import TASKS
from .router import ARCHITECTURES, Router


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def save_expert(bank, task, folder, training, backbone=BACKBONE_ID):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "manifest.json").exists():
        raise FileExistsError(f"Checkpoint already exists: {folder}")
    if training.get("steps", 0) < 1:
        raise ValueError("Cannot export an untrained expert")
    save_file(bank.expert_tensors(task), str(folder / "adapter.safetensors"))
    manifest = {
        "format": "aoe-dit-expert-v1",
        "backbone": backbone,
        "source_revision": SOURCE_REVISION,
        "task": task,
        "rank": bank.rank,
        "scale": bank.scale,
        "tasks": list(bank.tasks),
        "targets": sorted(bank.layers),
        "training": training,
        "sha256": sha256(folder / "adapter.safetensors"),
    }
    write_json(folder / "manifest.json", manifest)
    return manifest


def load_expert(bank, task, folder, backbone=BACKBONE_ID):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    if meta.get("training", {}).get("steps", 0) < 1:
        raise ValueError("Expert manifest must identify a trained checkpoint")
    expected = {
        "format": "aoe-dit-expert-v1",
        "backbone": backbone,
        "source_revision": SOURCE_REVISION,
        "task": task,
        "rank": bank.rank,
        "scale": bank.scale,
        "tasks": list(bank.tasks),
        "targets": sorted(bank.layers),
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Expert {key} mismatch: expected {value!r}, got {meta.get(key)!r}")
    if sha256(folder / "adapter.safetensors") != meta["sha256"]:
        raise ValueError("Expert checksum mismatch")
    bank.load_expert(task, load_file(str(folder / "adapter.safetensors")))
    return meta


def bank_fingerprint(folder, paths=None):
    paths = paths or {}
    fingerprints = []
    for task in TASKS:
        location = Path(paths.get(task, Path(folder) / task))
        fingerprints.append(task + ":" + sha256(location / "adapter.safetensors"))
    return hashlib.sha256("\n".join(fingerprints).encode()).hexdigest()


def load_bank(bank, folder, backbone=BACKBONE_ID):
    metadata = {task: load_expert(bank, task, Path(folder) / task, backbone) for task in bank.tasks}
    bank.freeze()
    return metadata


def save_router(router, folder, fingerprint, training, backbone=BACKBONE_ID):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "manifest.json").exists():
        raise FileExistsError(f"Checkpoint already exists: {folder}")
    weights = {k: v.detach().cpu().contiguous() for k, v in router.state_dict().items()}
    save_file(weights, str(folder / "router.safetensors"))
    write_json(
        folder / "manifest.json",
        {
            "format": "aoe-dit-router-v2",
            "backbone": backbone,
            "bank_sha256": fingerprint,
            "router": router.specification(),
            "training": training,
            "sha256": sha256(folder / "router.safetensors"),
        },
    )


def load_router(folder, fingerprint, backbone=BACKBONE_ID):
    folder = Path(folder)
    metadata = json.loads((folder / "manifest.json").read_text())
    version = metadata.get("format")
    if version not in ("aoe-dit-router-v1", "aoe-dit-router-v2") or metadata.get("backbone") != backbone:
        raise ValueError("Router backbone or checkpoint format mismatch")
    if metadata.get("bank_sha256") != fingerprint:
        raise ValueError("Router was trained against a different expert bank")
    if metadata.get("training", {}).get("steps", 0) < 1:
        raise ValueError("Router is not trained")
    if sha256(folder / "router.safetensors") != metadata["sha256"]:
        raise ValueError("Router checksum mismatch")
    specification = dict(metadata["router"])
    if version == "aoe-dit-router-v1":
        if specification.get("architecture", "small") != "small":
            raise ValueError("v1 router architecture must be small")
        specification["architecture"] = "small"
    elif specification.get("architecture") not in ARCHITECTURES:
        raise ValueError("v2 router requires an explicit supported architecture")
    router = Router(**specification)
    router.load_state_dict(load_file(str(folder / "router.safetensors")), strict=True)
    return router, metadata
