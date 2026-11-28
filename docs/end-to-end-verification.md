# End-to-end verification — 2026-11-29

This historical audit used the original 62,627-parameter small router. The later
[1.33M residual router update](router-architecture.md) has separate verification
records listed in [verification/README.md](../verification/README.md).

The audit found and fixed failures in CUDA setup and memory reporting. The expanded
CPU suite passes **49 tests**. Both experiment profiles complete the full software
workflow with small instances of the actual DiT4SR and VAE architectures. Physical
32GB/80GB peak usage and pretrained photo restoration quality remain unverified.

## Full pretrained backbone check

A separate CPU check loaded the actual DiT4SR-q checkpoint in BF16, attached
rank-8 adapters to all 196 target layers, performed one expert optimizer update,
then trained the router through the frozen DiT and ran three denoising steps.
The complete DiT state hash was unchanged during router training, both CNN and
head gradients were nonzero, and the final latent was finite.

This check used synthetic 64-pixel-equivalent latents, a batch of one, public
null-prompt embeddings, and probe-only expert deltas. Its scheduler was explicitly
constructed for the diagnostic; the gated VAE and scheduler assets were not used.
It verifies the full backbone's computation and gradient path, not photo quality,
task specialization, or production-resolution memory. The probe experts were not
exported. See [the recorded result](../verification/pretrained-contract.json).

## Expert freezing

- Each of `noise`, `blur`, and `jpeg` is checked under both profiles' rank,
  microbatch, and accumulation settings. Only the selected adapter's parameters
  change during its optimizer update; the backbone and other adapters stay exact.
- After freezing, every backbone and adapter parameter remains bitwise unchanged
  and has no gradient during router optimization. Both the input CNN and router
  head receive nonzero gradients.
- FP32 and BF16 backbone checks exercise non-reentrant checkpoint recomputation
  with FP32 adapters. BF16 checks use CPU autocast, not CUDA kernels.
- Resuming the expert or any of the four router modes produces exactly the same
  weights and Adam state as uninterrupted CPU training.

## Input-and-timestep routing

- Coefficients are normalized, nonnegative, differentiable with respect to the
  image and timestep, and independent between samples in a batch.
- `constant`, `time`, `input`, and `both` obey their intended input dependencies.
- Inference passes the scheduler's normalized timestep to the router and executes
  exactly one DiT forward per denoising step. Changing the observed image while
  retaining the same latent conditioning and seed changes the routing and result.
- Both profile workflows cover caching, preflight, three expert checkpoints,
  four separately trained routers, nine evaluation policies, checkpoint reload,
  and multi-tile rectangular inference with exact 4× output dimensions.
- These workflows preserve rank 8/32, microbatch 1/2, and accumulation 8/4. They
  reduce the architecture and HR size to 64 pixels and use two sampling steps;
  they are software checks, not production-scale memory or quality measurements.

## Memory enforcement fixes

1. **Default CUDA selection:** `cuda` is resolved to the current CUDA index before
   calling `set_device`. The old call failed PyTorch's real index validation.
2. **Existing reservations:** initialization rejects reservations already above
   the calculated allocator allowance. Lowering the fraction alone does not
   release existing live tensors or cached blocks.
3. **Native BF16:** initialization rejects GPUs that report only BF16 emulation.
4. **Initialization failure reports:** cache preparation, training, inference,
   and evaluation now write a failed memory report even if CUDA setup or model
   loading fails. Previously these errors occurred outside the report handler.
5. **GPU cache preparation:** optional `prepare --device cuda` now uses the same
   allocator guard and memory reporting as the other GPU entry points.

Nine CUDA boundary tests retain PyTorch's device-selection argument validation
while substituting hardware calls. They check both decimal-GB limits, explicit GPU
indices, existing external usage, physical-capacity clamping, and sampled overruns.
Eight failure-path tests cover unavailable CUDA and model-loading OOMs across four
entry points. These simulations do **not** constitute GPU measurements.

On an otherwise available device with sufficient capacity, the allocator limits
are at most 30 GB for the 32 GB profile and 76 GB for the 80 GB profile. Existing
usage outside the allocator is subtracted as well. The code records allocator
peaks and samples whole-device usage; it cannot enforce a whole-device cap against
arbitrary concurrent processes or measure every transient external allocation.

The relevant framework contracts are documented in PyTorch 2.9's
[device selection](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.set_device.html),
[allocator fraction](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.memory.set_per_process_memory_fraction.html),
and [activation checkpointing](https://docs.pytorch.org/docs/2.9/checkpoint.html)
references. Device-index and BF16 behavior were also checked against the installed
PyTorch 2.9.1 source.

## Reproducing the checks

From the installed repository environment:

```bash
pytest -q
ruff check src/aoe_dit tests
ruff format --check src/aoe_dit tests
bash -n scripts/run_32gb.sh scripts/run_80gb.sh
aoe-dit smoke --output runs/verification-smoke
```

After obtaining the gated VAE/scheduler assets, run the full-size memory checks on
the target CUDA machines:

```bash
aoe-dit preflight --profile 32gb --assets assets --output runs/verify-32gb.json
aoe-dit preflight --profile 80gb --assets assets --output runs/verify-80gb.json
```

Actual experiment runs also enforce the guard and produce per-stage reports.
A successful CPU run is explicitly marked `cpu_only_not_vram_verified`.
See [verification records](../verification/README.md) for observed results and
the remaining hardware and asset limitations.
