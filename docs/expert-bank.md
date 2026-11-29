# Seven-task photo expert bank

The photo preset contains `noise`, `blur`, `jpeg`, `motion`, `defocus`,
`lowlight`, and `haze`, in that order. Each expert is a task LoRA on the same
DiT4SR-q backbone. Experts train separately and remain frozen while the
image-and-timestep router learns their parameter mixture.

## Task data

| Task | Synthetic training degradation | Main limitation |
| --- | --- | --- |
| `noise` | Additive Gaussian noise in LR RGB | Not calibrated sensor/RAW noise |
| `blur` | Gaussian HR blur before downsampling | Original baseline, not a model of every optical blur |
| `jpeg` | LR JPEG compression | Does not model every codec or repeated recompression |
| `motion` | Directional HR line kernel, random length/angle | Spatially invariant; no camera trajectory or object-motion segmentation |
| `defocus` | HR disk kernel, random radius | Spatially invariant; no scene depth or lens-specific bokeh |
| `lowlight` | Reduced exposure, gamma, Poisson and read-noise RGB proxy | Not a physical RAW/ISP pipeline |
| `haze` | Smooth synthetic transmission and atmospheric-light blending | Transmission is not derived from scene depth |

New `prepare` and `make-eval` runs generate seven individual task samples and one
mixed sample per HR crop/variant. Photo mixtures select two or three tasks with
at most one blur type. The application order is optical blur, downsampling,
haze, low light, additive noise, then JPEG, for whichever components are selected.
The old three-task set retains its original mixed recipe and random draws.

Seeds and degradation parameters are saved. These generators are controlled
proxies, not evidence of real-photo specialization. Independent real paired data
is needed to validate motion, defocus, low-light, and haze restoration. Broader
task coverage is motivated by work such as
[InstructIR](https://arxiv.org/abs/2401.16468), which evaluates denoising,
deblurring, dehazing, deraining, and low-light enhancement; its results do not
establish performance of this DiT/LoRA mixture. No weights or source from that
model are imported.

## New experiments and subsets

```bash
aoe-dit prepare --images /absolute/path/to/train-HR --output data/photo7-train \
  --assets assets --profile 32gb --variants 4 --device cpu
aoe-dit make-eval --images /absolute/path/to/validation-HR --output data/photo7-eval \
  --profile 32gb --seed 10000
bash scripts/run_32gb.sh data/photo7-train data/photo7-eval runs/photo7-32gb
bash scripts/run_80gb.sh data/photo7-train data/photo7-eval runs/photo7-80gb
```

To keep the original setup, add `--tasks noise blur jpeg` to both data commands.
Other subsets are supported, for example `--tasks noise jpeg lowlight`.
Experiments infer task selection from the cache unless `--tasks` is supplied.
The requested tasks must be represented in both dataset manifests. Router cache
sampling excludes mixtures containing tasks outside the selected bank.

Each seven-task experiment evaluates 13 policies: the base model, seven single
experts, uniform mixing, and four separately trained conditioning ablations.
Routing JSON includes ordered task names so coefficients can be interpreted.

## Reuse the original three experts

Prepare seven-task data, then run:

```bash
bash scripts/run_32gb.sh data/photo7-train data/photo7-eval runs/photo7-expanded \
  --import-bank runs/old-three/bank
```

The experiment copies compatible existing adapters, trains the four missing
ones, and trains new routers over the complete seven-expert bank. Imported
adapter files remain unchanged. Use a matching rank: a rank-8 bank can be reused
in an 80GB run with `--rank 8`, but not in the default rank-32 run. Backbone
revision, task, rank, scale, target layers, tensor shapes, training status, and
checksums are still checked. Adapters from unrelated backbones cannot be mixed.

The experiment writes an explicit bank manifest:

```json
{
  "format": "aoe-dit-bank-v1",
  "tasks": ["noise", "blur", "jpeg", "motion", "defocus", "lowlight", "haze"]
}
```

Each listed task has `TASK/adapter.safetensors` and `TASK/manifest.json` under
the bank directory. Existing banks without `bank.json` are accepted when their
expert manifests unambiguously agree on the task list and every file is present.
A bank assembled from experts trained with different task lists needs `bank.json`.

Expert manifests retain their original training task lists. Those lists need
not match the destination bank because each adapter stores only its own delta.
The bank manifest defines inference order. Router fingerprints cover that order
and every expert weight file; changing either invalidates the saved router.
Existing three-output routers load as before, but cannot be resumed as
seven-output routers. Start new router training after expanding the bank.

## Memory and compute

| FP32 expert weight storage only | Rank 8 / 32GB profile | Rank 32 / 80GB profile |
| --- | ---: | ---: |
| Three experts | 79,036,416 bytes | 316,145,664 bytes |
| Seven experts | 184,418,304 bytes | 737,673,216 bytes |
| Added storage | 105,381,888 bytes | 421,527,552 bytes |

The seven-output residual router has 1,328,007 parameters, just 1,028 more than
the three-output router. The image encoder still runs once per inference tile.
Each denoising step still performs one DiT forward, but adapted layers evaluate
seven LoRA branches instead of three. LoRA branch work therefore grows with
the expert count; total DiT runtime is not multiplied by that ratio.

Preflight instantiates the complete selected bank, performs expert and router
optimizer steps, and retains the existing decimal 32/80GB budget guards. When
expanding a partial bank, missing experts get distinct probe-only deltas so the
check includes their memory and gradient paths. They are never exported as
trained weights. The report identifies every synthetic probe task.

These byte counts exclude activations, gradients, optimizer state, and CUDA
workspaces. Actual GPU peaks and restoration quality still require hardware
experiments; adding expert types does not itself train or validate expertise.
