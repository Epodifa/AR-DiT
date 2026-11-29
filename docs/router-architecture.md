# Residual degradation router

Seven-task photo runs in both profiles use a **1,328,007-parameter** router
conditioned on the degraded input image and the scheduler's normalized timestep.
The encoder and mixing head are trained together through the frozen backbone and
the selected frozen task LoRAs. The original three-task router has 1,326,979
parameters. The code does not supply pretrained router weights.

## Architecture

1. Resize the observed LR RGB image to 128×128 and concatenate its three-channel
   high-pass residual, producing six input channels.
2. Apply three residual blocks with 64, 128, and 256 channels and strides 1, 2,
   and 2. Each block has two bias-free 3×3 convolutions and a bias-free 1×1
   projection shortcut. GroupNorm with eight groups normalizes each convolution's
   output; SiLU follows the first convolution and the residual addition.
3. Global average pooling yields a 256-dimensional image representation.
4. Concatenate the normalized timestep and eight sine/cosine frequency pairs,
   giving 273 features. The mixing head is 273→256→256→K with SiLU hidden
   activations and a softmax over the bank's ordered K experts.

The image encoder contains **1,190,272** parameters and the `both` mixing head
contains **137,735** for seven experts (**136,707** for three). Every parameter participates in routing; the count does not
include unused capacity. GroupNorm uses per-sample statistics, so microbatches of
one or two do not depend on other images or accumulated running statistics.

The encoder runs once per inference tile, on the same device as the DiT. Its
features are reused across denoising steps. Each step computes the mixing head
and performs one DiT forward. Routing remains one coefficient vector per image
and timestep, shared across DiT blocks; this is not spatially varying routing.

## Baseline and ablations

| Mode | Residual, seven experts | Small, seven experts | Residual, three experts | Small, three experts |
| --- | ---: | ---: | ---: | ---: |
| `constant` | 7 | 7 | 3 | 3 |
| `time` | 72,199 | 1,607 | 71,171 | 1,347 |
| `input` | 1,323,655 | 61,799 | 1,322,627 | 61,539 |
| `both` | 1,328,007 | 62,887 | 1,326,979 | 62,627 |

`constant` learns K global logits. `time` omits the image encoder. `input`
omits timestep features. The original architecture retains its three-convolution
encoder, width 64, and two-linear-layer head. These conditioning ablations have
different capacities; they are not parameter-matched architecture comparisons.

`--router-architecture residual|small` is supported by `train-router`,
`preflight`, `experiment`, and `smoke`. New runs default to `residual`.
Experiment preflight always checks the selected architecture in `both` mode,
which includes the largest router among that architecture's ablations.

CLI workflows derive K from task/bank metadata. For source compatibility, the
low-level `Router()` and `ExpertBank()` constructors retain their original
three-expert defaults; explicitly pass `experts=len(tasks)` and `tasks=tasks`
when constructing a different bank directly.

## Checkpoint compatibility

New router exports use `aoe-dit-router-v2` and record architecture, width, mode,
and expert count. They retain strict tensor loading, checksums, backbone identity,
and the fingerprint of the exact expert bank used for training. Existing v1
router checkpoints are explicitly interpreted as `small`; their tensor names
and predictions are preserved. Expert checkpoint format and weights are unchanged.

Resuming without `--router-architecture` uses the saved architecture. Explicitly
selecting a different architecture fails before optimization. To move from an
old router to the new one, start new router training against the same frozen
expert bank. Old router weights and optimizer state cannot be resized into the
new architecture. Both architectures are automatically loaded for inference.
Changing the expert set or order also requires a new router. Seven-task runs
record task names in the router manifest and reject incompatible counts or order.

## Capacity rationale and limits

The scale is motivated by the degradation encoders in
[AirNet](https://github.com/XLearning-SCU/2022-CVPR-AirNet/blob/bedea82f7f7a71f135bcc026fd02ea9f2feaa710/net/encoder.py)
and [DASR](https://github.com/SYSU-SAIL/DASR/blob/51524af8021c94a502ee002e135867a1b75dc7d0/model/blindsr.py).
This is an independently implemented router, using six-channel input, GroupNorm,
SiLU, and timestep conditioning. It imports neither their source nor pretrained
weights and does not reproduce their contrastive training. Their results motivate
an experiment at this capacity; they do not establish that this router will beat
the small baseline. The
[GroupNorm paper](https://arxiv.org/abs/1803.08494) and
[PyTorch API](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GroupNorm.html)
describe normalization independent of batch size.

Seven-expert FP32 router weights occupy 5,312,028 bytes. Weights, gradients, and two Adam
moment tensors total about 21.25 MB before optimizer scalars, activations, and
temporary buffers. This arithmetic is not a peak-memory measurement. The existing
32/80GB runtime guards remain in effect, and preflight must pass on the actual GPU
with the selected architecture. Real-photo quality and convergence require
training and held-out comparisons using the same expert bank and data.
