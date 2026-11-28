# AoE-DiT

The default implementation is a photo super-resolution experiment package with frozen task-specific experts. See the [replacement rationale and instructions for accessing the previous implementation](docs/implementation-decision.md) for a comparison with the original class-conditional shared-basis model. The previous `AoE_DiT`/`AR_DiT` Python APIs and checkpoint formats are incompatible with this package.

This research code mixes **parameter deltas from frozen task-specific DiT experts** according to the input image's condition and the current denoising timestep. The default tasks are `noise`, `blur`, and `jpeg`, with 4× upsampling.

The model uses **one public DiT4SR-q backbone and three task-specific LoRAs**. Each LoRA is first trained on its task's data. The backbone and all LoRAs are then frozen while only the input feature CNN and router are trained. Each denoising step runs the DiT once.

```math
\alpha(y,t)=\operatorname{softmax}(g_\phi(c_\phi(y),t)),\qquad
W_\ell(y,t)=W_\ell^{SR}+\sum_{k\in\{noise,blur,jpeg\}}\alpha_k(y,t)s_kB_{\ell,k}A_{\ell,k}
```

Each linear layer computes `W0(x) + Σ α[k] B[k](A[k](x))`, giving the exact sum of LoRA deltas without averaging `A` and `B` independently. Coefficients can differ between images; all DiT blocks share the coefficients for a given image and timestep. The input CNN reads LR RGB and high-frequency residuals without requiring ground-truth degradation labels.

The default **residual router has 1,326,979 trainable parameters** in `both` mode. Its image encoder uses three residual stages (64/128/256 channels) with GroupNorm, followed by a timestep-conditioned mixing head. The image is encoded once per inference tile; only the head runs at each denoising step. Both memory profiles use this router. The original 62,627-parameter router remains available with `--router-architecture small`. See [router architecture and compatibility](docs/router-architecture.md).

## Two VRAM profiles

| Setting | `32gb` | `80gb` |
| --- | ---: | ---: |
| Target total VRAM ceiling | 32 GB | 80 GB |
| Headroom outside the allocator | 2 GB | 4 GB |
| Shared DiT4SR-q parameters | 2,716,814,144 | Same |
| LoRA rank per expert | 8 | 32 |
| Trainable parameters per expert | 6,586,368 | 26,345,472 |
| Combined FP32 weights of three experts | About 79 MB | About 316 MB |
| Default input-and-timestep router parameters | 1,326,979 | Same |
| Square HR crop/tile | 512×512 | 512×512 |
| Training microbatch | 1 | 2 |
| Gradient accumulation | 8 | 4 |
| Effective batch size | 8 | 8 |
| Default inference steps | 40 | 40 |
| Backbone / trainable parameter dtype | BF16 / FP32 | BF16 / FP32 |

Loading the downloaded checkpoint confirmed about 5.434 GB of BF16 backbone parameters and 0.453 GB of positional embedding buffers. **These figures are not peak training VRAM.** Activations, gradients, Adam state, and CUDA workspaces add to the total. Both profiles specify target ceilings; `preflight` must pass on the actual GPU before the configuration can be considered feasible in that environment.

HR/LR VAE latents are cached in advance, keeping the VAE off the training GPU. Public null-prompt embeddings eliminate the need to load text encoders. During inference, the VAE processes one tile at a time on the CPU. This saves GPU memory at the cost of CPU preprocessing and decoding time.

`MemoryGuard` sets a PyTorch allocator limit in **decimal GB**, accounting for existing GPU usage. It records peak allocated/reserved memory during actual forward, backward, and Adam steps, plus samples of total GPU usage at each stage. It cannot enforce a limit on transient allocations outside PyTorch, so the profiles combine headroom with measurement. Budget overruns and OOMs are reported as failures.

CUDA setup resolves the current device index, requires native BF16 support, and rejects existing reservations above the allocator allowance. Cache preparation, training, inference, and evaluation retain failure reports even when setup or model loading fails. Optional GPU cache preparation uses the same guard.

## Verification status

- Two official DiT4SR source files and the **6,588,529,984-byte DiT4SR-q checkpoint** were imported. BF16 CPU loading and adapter installation on 196 target layers were verified.
- No compatible pretrained DiT4SR expert bank for `noise/blur/jpeg` was found. The imported backbone provides general SR; the three task experts must be trained using this code. The `q/f/r1` variants are not treated as distinct task experts.
- A small instance of the **actual DiT4SR architecture** verified expert training → router training with a frozen bank → checkpoint reloading → denoising. This does not establish pretrained SR quality or GPU memory usage.
- The development host is macOS without CUDA. **Actual 32GB/80GB memory usage, real-photo restoration quality, and long-run training convergence remain unverified.**
- The SD3.5 VAE and scheduler download remains incomplete because it requires access approval and authentication for the user's Hugging Face account. After approval, continue with `fetch --component base` below.

Verification records are in `verification/`. See [THIRD_PARTY.md](THIRD_PARTY.md) for source provenance and licenses. **The DiT4SR source is subject to noncommercial research terms.**

The [2026-11-29 end-to-end audit](docs/end-to-end-verification.md) documents the earlier 49-test audit. The expanded verification for the residual router is recorded in [verification/README.md](verification/README.md). Hardware boundary simulations are not physical VRAM measurements.

## Installation

Clone the GitHub repository and run these commands from its root. The package previously published under `experiments/dit4sr-sr` has moved to the repository root.

The target environment is Python 3.11/3.12 with a BF16-capable NVIDIA CUDA GPU. The following example installs for Linux CUDA. Select a wheel compatible with your GPU driver using the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[dit4sr,dev]'
pytest -q
aoe-dit smoke --output runs/smoke
```

For macOS/CPU checks, omit the CUDA wheel installation line. The included `uv.lock` also supports pinned dependencies through `uv sync --extra dit4sr --extra dev`. Verify CUDA runtime and driver compatibility on the target server.

If an editable installation on macOS raises `ModuleNotFoundError: aoe_dit`, Python may be skipping a `.pth` file with the Finder hidden flag. This occurred in the development environment. A regular installation with `python -m pip install --force-reinstall --no-deps .`, or installing the distribution wheel, removes the dependency on that `.pth` file.

For LPIPS, run `python -m pip install -e '.[dit4sr,metrics]'` and add `--lpips` to evaluation. LPIPS runs on the CPU. The default PSNR and SSIM metrics require no additional model downloads.

## Importing external models

```bash
# Public DiT4SR-q weights and null-prompt tensors
aoe-dit fetch --component dit --assets assets

# Run after accepting the SD3.5 model terms with your own account
hf auth login
aoe-dit fetch --component base --assets assets
aoe-dit verify-assets --assets assets
```

The public DiT weights were downloaded and verified on the development host; they are not included in the GitHub repository. Run the commands above after a fresh clone. Existing local downloads are reused from the cache. Keep account tokens out of source code, command arguments, and Git. Download revisions and SHA256 hashes are recorded in `assets/*_provenance.json`. `assets/` and training outputs are excluded from Git.

## Preparing data

Use HR photos you have permission to use, and **split train and validation sets by original image**. With the default settings, each image's shorter side must be at least 512 pixels. Cache and output directories must be empty.

```bash
aoe-dit prepare --images /absolute/path/to/train-HR \
  --output data/train-cache --assets assets --profile 32gb \
  --variants 4 --seed 42 --device cpu

aoe-dit make-eval --images /absolute/path/to/validation-HR \
  --output data/eval --profile 32gb --variants 1 --seed 10000
```

Both profiles use the same resolution and scale, so they share the cache and evaluation data. `prepare` generates noise, blur, JPEG, and mixed examples for each HR crop. Noise is Gaussian noise in LR RGB; blur applies Gaussian blur at HR before downsampling; JPEG compresses the LR image. The mixed sequence is blur → downsampling → noise → JPEG. The manifest records degradation types, strengths, and seeds. Caching the VAE posterior **mode** supports reproducibility.

This degradation model is intended for initial controlled experiments. It has not been validated as a comprehensive model of camera RAW noise, motion blur, spatially mixed degradation, or repeated recompression. Each cached variant reuses a fixed crop and degradation, so prepare enough original images and variants.

## Memory preflight

```bash
aoe-dit preflight --profile 32gb --assets assets --output runs/preflight-32gb.json
aoe-dit preflight --profile 80gb --assets assets --output runs/preflight-80gb.json
```

Preflight loads the full-size DiT and performs three optimizer updates per training stage by default. Each update uses the profile's accumulation setting, including memory measurements after Adam state has been allocated. Synthetic expert deltas used to probe router training are **used only for the check and never exported as expert checkpoints**. To check an already trained bank, add `--bank runs/32gb/bank`.

Preflight measures the default 1.33M residual router and records its architecture and exact parameter count. Use the same `--router-architecture` for preflight and training; `experiment` propagates it automatically.

On OOM, inspect the output JSON, adjust settings such as `--microbatch 1 --accumulation 8`, and save a new report. If you reduce the HR size, rebuild the latent cache with the same `--hr-size`. The code does not silently change resolution or scale.

## Running both experiments

```bash
bash scripts/run_32gb.sh data/train-cache data/eval runs/32gb
bash scripts/run_80gb.sh data/train-cache data/eval runs/80gb
```

Each command runs the following stages **sequentially**:

1. Measure actual GPU memory usage with preflight.
2. Train the noise, blur, and JPEG experts separately, with 2,000 optimizer steps each by default.
3. Freeze the three experts and backbone, then **train separate** `constant`, `time`, `input`, and `both` routers, with 1,000 steps each by default.
4. Compare the base model, each single expert, uniform mixing, and all four routers using the same bank, evaluation images, seed, and 40 denoising steps.
5. Save images, per-step mixing coefficients, per-task PSNR/SSIM, timings, and memory reports.

The 2,000/1,000-step defaults are initial experiment budgets, not convergence guarantees. For an end-to-end check on a small dataset, run:

```bash
bash scripts/run_32gb.sh data/train-cache data/eval runs/quick-32gb \
  --expert-steps 10 --router-steps 5 --modes both --denoise-steps 4
```

To compare both profiles at the same LoRA rank, add `--rank 8` to the 80GB experiment. The default rank-8 versus rank-32 setup compares capacity under different memory budgets. Assess the effect of routing through **comparisons using the same frozen bank within each profile**.

Both launchers default to `--router-architecture residual`. To compare against the original router while reusing the same trained experts, use a separate output directory:

```bash
bash scripts/run_32gb.sh data/train-cache data/eval runs/32gb-small \
  --router-architecture small --import-bank runs/32gb/bank
```

## Individual training, resuming, and external banks

```bash
aoe-dit train-expert --task noise --profile 32gb --assets assets \
  --cache data/train-cache --steps 2000 --output runs/noise

# Resume with the same settings to 4,000 total steps, using a new output directory.
aoe-dit train-expert --task noise --profile 32gb --assets assets \
  --cache data/train-cache --steps 4000 --output runs/noise-continued \
  --resume runs/noise/checkpoint-0002000

aoe-dit train-router --profile 32gb --assets assets --cache data/train-cache \
  --bank runs/32gb/bank --mode both --steps 1000 --output runs/router-both
```

New training uses the residual router unless `--router-architecture small` is specified. On `--resume`, an omitted architecture follows the saved checkpoint; an explicit conflicting architecture is rejected. Existing v1 small-router checkpoints load unchanged. Start a new router training run to use the larger architecture with an existing expert bank; resuming does not expand old weights. Inference detects either architecture from its checkpoint.

The default loss is flow velocity MSE with uniformly sampled training timesteps.
For `z_t=(1-sigma)z_hr+sigma*noise`, the target is `noise-z_hr`.
`--objective reconstruction` uses MSE between `z_t-sigma*v` and `z_hr`.
These objectives differ; the implementation does not claim to reproduce all weighting settings from the original paper.
Time conditioning normalizes the scheduler's actual timestep rather than the loop index.

To import compatible external experts, arrange them as follows and pass `--import-bank /path/to/bank` to `experiment`:

```text
bank/
  noise/{adapter.safetensors,manifest.json}
  blur/{adapter.safetensors,manifest.json}
  jpeg/{adapter.safetensors,manifest.json}
```

Use the `aoe-dit-expert-v1` format produced by `save_expert()`. Validation checks the backbone ID/revision, original source revision, task, rank, LoRA scale, target layers, tensor shapes, SHA256 hashes, and training steps. Renaming files does not make SDXL/UNet LoRAs or weights from different DiT backbones compatible. Each router is also bound to the **fingerprints of all three expert files used during training** and rejects a different bank. Automatic conversion from other libraries' formats is not included.

## Upsampling a photo

```bash
aoe-dit infer --profile 32gb --assets assets \
  --bank runs/32gb/bank --router runs/32gb/routers/both/checkpoint-0001000 \
  --input /absolute/path/to/photo.jpg --output runs/photo-x4.png
```

Rectangular photos are processed as square HR tiles, with weighted blending in overlapping regions to produce exactly 4× the input dimensions. The default overlap is 64 HR pixels, and only one tile is processed on the GPU at a time. The original DiT4SR control MLP assumes a square token grid, so rectangular latents are not passed directly to it. Tile seams and texture differences between tiles still require evaluation on real photos.

The default uses the official null-prompt conditioning and CFG=1. These conditions differ from official DiT4SR results that use captions, LLaVA, and CFG. `--text` accepts safetensors containing `[1,L,4096] text` and `[1,2048] pooled` embeddings from the same base model. The text hashes must match between router training and inference.

Use `--policy uniform|noise|blur|jpeg|base` for comparisons. `--policy argmax` is an **inference diagnostic** that applies argmax to a trained soft router; it is not a separately trained hard-routing model.

## Evaluation and outputs

```bash
aoe-dit evaluate --profile 32gb --assets assets \
  --bank runs/32gb/bank --router runs/32gb/routers/both/checkpoint-0001000 \
  --eval-set data/eval --train-cache data/train-cache --output runs/eval-both
```

PSNR and SSIM use `[0,1]` RGB without border cropping. SSIM uses an 11×11 Gaussian window with sigma 1.5 and valid-window evaluation. These values are not directly comparable with Y-channel or shaved-border results from other papers. `experiment` rejects train/evaluation originals with duplicate file SHA256 hashes. Near-duplicates and different encodings of the same photo must be removed separately.

- `comparison.json`: Per-task comparisons across the experiment.
- `evaluation/*/metrics.json`: Per-image and per-task quality metrics and timings.
- `evaluation/*/*.routing.json`: Expert coefficients for each tile and denoising step.
- `*/memory.json`, `preflight.json`: GPU type, budget, peak allocated/reserved memory, and total GPU usage samples.
- `experts/*/checkpoint-*`, `routers/*/checkpoint-*`: Safetensors, manifests, and Adam state for resuming.
- `loss.jsonl`, `run.json`, `latest.json`: Training curves, configuration, and the latest checkpoint location.

First verify that each expert improves on its assigned task. Then evaluate whether `both` outperforms constant mixing, time-only routing, and input-only routing. Frozen convex mixing may fail to improve performance if the experts lack specialization or independently trained LoRAs interfere. Improvement must be established experimentally; the code does not guarantee it.

## Code map

| File | Purpose |
| --- | --- |
| `mixing.py` | Exact LoRA delta summation, expert freezing, and coefficient preservation during checkpoint recomputation |
| `router.py` | Input CNN, timestep router, and four conditioning ablations |
| `training.py` | Task expert training, router training with a frozen bank, and optimizer resume |
| `data.py` | Degradation generation, VAE caching, and tile geometry |
| `inference.py` | FlowMatch Euler inference and tile blending |
| `memory.py`, `preflight.py` | 32/80 GB caps and memory measurements during actual computation |
| `checkpoints.py`, `assets.py` | External model/expert compatibility and provenance |
| `experiment.py`, `cli.py` | Entry points for both experiments |

This experiment extends Remix-DiT's **parameter mixing** to frozen task experts, input conditioning, and super-resolution. It does not reproduce Remix-DiT's joint training of bases and coefficients. References and pinned sources are recorded in [THIRD_PARTY.md](THIRD_PARTY.md).
