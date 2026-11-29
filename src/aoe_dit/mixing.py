"""Exact LoRA delta mixing inside ONE DiT, not an ensemble of DiT predictions."""

import math
import re
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .tasks import LEGACY_TASKS, validate_tasks

_coefficients = ContextVar("aoe_coefficients", default=None)
TASKS = LEGACY_TASKS  # Preserve the original low-level API default.
TARGET_PATTERN = r"transformer_blocks\.\d+\.(attn2?\.(to_[qkv]|to_out\.0)|ff\.net\.(0\.proj|2))$"


@contextmanager
def mixture(coefficients):
    token = _coefficients.set(coefficients)
    try:
        yield
    finally:
        _coefficients.reset(token)


class Adapter(nn.Module):
    def __init__(self, in_features, out_features, rank, device):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))


class ExpertLinear(nn.Module):
    def __init__(self, base, experts, rank, scale=1.0):
        super().__init__()
        if rank < 1 or experts < 1:
            raise ValueError("rank and experts must be positive")
        self.base = base.requires_grad_(False)
        self.scale = float(scale)
        self.adapters = nn.ModuleList(
            [Adapter(base.in_features, base.out_features, rank, base.weight.device) for _ in range(experts)]
        )

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        alpha = _coefficients.get()
        if alpha is None:
            raise RuntimeError("ExpertLinear requires an active mixture context")
        if alpha.ndim != 2 or alpha.shape != (x.shape[0], len(self.adapters)):
            raise ValueError("mixture must have shape [batch, number of experts]")
        result = self.base(x)
        # Exact W0*x + sum(alpha_k * s_k * B_k*A_k*x). Never average A and B separately.
        # https://huggingface.co/blog/peft_merging#concatenation-cat
        for k, adapter in enumerate(self.adapters):
            delta = F.linear(F.linear(x.to(adapter.a.dtype), adapter.a), adapter.b)
            weight = alpha[:, k].reshape((-1,) + (1,) * (x.ndim - 1))
            result = result + (weight * delta * self.scale).to(result.dtype)
        return result


class CheckpointBlock(nn.Module):
    """Capture each forward's coefficients so checkpoint recomputation is reentrant-safe."""

    def __init__(self, block, enabled=True):
        super().__init__()
        self.block = block
        self.enabled = enabled

    def forward(self, *args, **kwargs):
        alpha = _coefficients.get()

        def run(coefficients, *a, **kw):
            with mixture(coefficients):
                return self.block(*a, **kw)

        if self.enabled and torch.is_grad_enabled():
            # Non-reentrant supports frozen inputs and gradients through alpha.
            # https://docs.pytorch.org/docs/2.9/checkpoint.html
            return checkpoint(run, alpha, *args, use_reentrant=False, **kwargs)
        return run(alpha, *args, **kwargs)


class ExpertBank:
    def __init__(self, model, rank, tasks=TASKS, scale=1.0, pattern=TARGET_PATTERN):
        tasks = validate_tasks(tasks)
        self.model, self.rank, self.tasks, self.scale = model, rank, tuple(tasks), float(scale)
        self.layers = {}
        model.requires_grad_(False)
        for name, module in list(model.named_modules()):
            if isinstance(module, nn.Linear) and re.fullmatch(pattern, name):
                parent_name, _, leaf = name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                wrapped = ExpertLinear(module, len(tasks), rank, scale)
                setattr(parent, leaf, wrapped)
                self.layers[name] = wrapped
        if not self.layers:
            raise ValueError(f"No linear layers matched adapter target pattern: {pattern}")
        self.freeze()

    def freeze(self):
        self.model.requires_grad_(False)
        for p in self.model.parameters():
            p.grad = None

    def train_expert(self, task):
        self.freeze()
        index = self.tasks.index(task)
        parameters = []
        for layer in self.layers.values():
            for p in layer.adapters[index].parameters():
                p.requires_grad_(True)
                parameters.append(p)
        return parameters

    def expert_tensors(self, task):
        index = self.tasks.index(task)
        return {
            f"{name}.{key}": value.detach().cpu().contiguous()
            for name, layer in self.layers.items()
            for key, value in layer.adapters[index].named_parameters()
        }

    def load_expert(self, task, tensors):
        expected = self.expert_tensors(task)
        if set(expected) != set(tensors):
            raise ValueError("Expert target layers do not match this backbone")
        for key, value in tensors.items():
            if value.shape != expected[key].shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid expert tensor: {key}")
        index = self.tasks.index(task)
        with torch.no_grad():
            for name, layer in self.layers.items():
                for key, value in layer.adapters[index].named_parameters():
                    value.copy_(tensors[f"{name}.{key}"].to(value))

    def enable_checkpointing(self):
        # Upstream checkpoint contexts would outlive the per-forward mixture context.
        self.model.gradient_checkpointing = False
        self.model.transformer_blocks = nn.ModuleList(
            [
                block if isinstance(block, CheckpointBlock) else CheckpointBlock(block)
                for block in self.model.transformer_blocks
            ]
        )
