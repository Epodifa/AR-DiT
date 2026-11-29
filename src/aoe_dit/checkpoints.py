"""Portable safetensors experts with strict backbone and bank compatibility checks."""

import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file, save_file

from .config import BACKBONE_ID, SOURCE_REVISION
from .router import ARCHITECTURES, Router
from .tasks import AVAILABLE_TASKS, validate_tasks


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
        "targets": sorted(bank.layers),
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Expert {key} mismatch: expected {value!r}, got {meta.get(key)!r}")
    if task not in validate_tasks(meta.get("tasks", ())):
        raise ValueError("Expert task is missing from its training tasks")
    if sha256(folder / "adapter.safetensors") != meta["sha256"]:
        raise ValueError("Expert checksum mismatch")
    bank.load_expert(task, load_file(str(folder / "adapter.safetensors")))
    return meta


def bank_tasks(folder):
    """Read explicit output order, or recover an unambiguous legacy bank."""
    folder = Path(folder)
    manifest = folder / "bank.json"
    if manifest.is_file():
        metadata = json.loads(manifest.read_text())
        if metadata.get("format") != "aoe-dit-bank-v1":
            raise ValueError("Unknown bank manifest format")
        tasks = validate_tasks(metadata.get("tasks", ()))
    else:
        manifests = [folder / task / "manifest.json" for task in AVAILABLE_TASKS]
        declared = [
            validate_tasks(json.loads(path.read_text()).get("tasks", ()))
            for path in manifests
            if path.is_file()
        ]
        if not declared:
            raise FileNotFoundError(f"No expert manifests in {folder}")
        if any(tasks != declared[0] for tasks in declared):
            raise ValueError("Expert training task lists differ; declare the bank order in bank.json")
        tasks = declared[0]
        if any(path.is_file() and path.parent.name not in tasks for path in manifests):
            raise ValueError("Extra experts require an explicit bank.json task list")
    for task in tasks:
        for filename in ("manifest.json", "adapter.safetensors"):
            if not (folder / task / filename).is_file():
                raise FileNotFoundError(f"Missing {task} expert file: {folder / task / filename}")
    return tasks


def save_bank_manifest(folder, tasks):
    tasks = validate_tasks(tasks)
    for task in tasks:
        for filename in ("manifest.json", "adapter.safetensors"):
            if not (Path(folder) / task / filename).is_file():
                raise FileNotFoundError(f"Cannot assemble bank: missing {task}/{filename}")
    write_json(Path(folder) / "bank.json", {"format": "aoe-dit-bank-v1", "tasks": list(tasks)})


def bank_fingerprint(folder, paths=None):
    paths = paths or {}
    fingerprints = []
    for task in bank_tasks(folder):
        location = Path(paths.get(task, Path(folder) / task))
        fingerprints.append(task + ":" + sha256(location / "adapter.safetensors"))
    return hashlib.sha256("\n".join(fingerprints).encode()).hexdigest()


def load_bank(bank, folder, backbone=BACKBONE_ID):
    if bank.tasks != bank_tasks(folder):
        raise ValueError("Expert bank tasks or output order mismatch")
    metadata = {task: load_expert(bank, task, Path(folder) / task, backbone) for task in bank.tasks}
    bank.freeze()
    return metadata


def save_router(router, folder, fingerprint, training, backbone=BACKBONE_ID, tasks=None):
    if tasks is not None:
        tasks = validate_tasks(tasks)
        if router.experts != len(tasks):
            raise ValueError("Router output count differs from bank tasks")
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
            **({"tasks": list(tasks)} if tasks is not None else {}),
            "training": training,
            "sha256": sha256(folder / "router.safetensors"),
        },
    )


def load_router(folder, fingerprint, backbone=BACKBONE_ID, tasks=None):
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
    if tasks is not None:
        tasks = validate_tasks(tasks)
        if router.experts != len(tasks) or tuple(metadata.get("tasks", tasks)) != tasks:
            raise ValueError("Router output count or tasks differ from the expert bank")
    router.load_state_dict(load_file(str(folder / "router.safetensors")), strict=True)
    return router, metadata
