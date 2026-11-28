# AoE-DiT

**Frozen task experts for super-resolution:** The [DiT4SR experiment package](experiments/dit4sr-sr/README.md)
adds noise, blur and JPEG LoRA specialists, image-and-timestep parameter mixing,
and separate 32 GB / 80 GB experiment profiles. It includes training, checkpoint
resume, tiled inference, router ablations and CUDA memory preflight. Run its
commands from `experiments/dit4sr-sr`; it has its own Python environment and does
not share the root-level `aoe_dit.py` import path. GPU memory and real restoration
quality still require validation on the target hardware and data.

**AoE** stands for **Addition of experts**. AoE-DiT is a DiT with shared basis weights mixed by diffusion time,
image content, and spatial region.

## Routing

The original implementation is interpreted as a dense basis-mixing model:

1. `n_experts` divides the 1,000 diffusion timesteps into contiguous groups.
   Each group learns a distribution over `n_basis` shared weight bases.
2. The content processor predicts another distribution from the input image.
   `AdaptiveExpertFusion` learns how to combine timestep and content routing.
3. With `use_spatial_coeffs=True`, the spatial generator predicts local routing.
   Its probabilities are averaged within each image patch, then combined with
   the global distribution as a prior:

   `patch_coeffs = softmax(log(local_patch_coeffs) + log(global_coeffs))`

4. Each patch uses these coefficients in the attention projections, MLP, and
   final output projection. Global mode uses a separate distribution per image.

The prior/local product is an explicit design choice inferred from the original
modules; the original README did not specify a fusion rule. A uniform local map
preserves the global distribution, and a uniform global prior preserves local
routing. There is no top-k selection: all bases contribute. In particular, the
spatial path evaluates each linear basis and mixes its outputs, so it does not
have the compute cost of a single dense DiT.

## Usage

```python
import torch
from aoe_dit import AoE_DiT

model = AoE_DiT(
    input_size=8, patch_size=2, in_channels=4,
    hidden_size=32, depth=1, num_heads=4, num_classes=5,
    n_basis=4, n_experts=8,
)
x = torch.randn(2, 4, 8, 8)
t = torch.tensor([20, 900])
y = torch.tensor([1, 2])
result = model(x, t, y)
prediction = result['output']  # [2, 8, 8, 8], learn_sigma=True
coeffs = result['spatial_coeffs']  # [2, 4, 4, 4], aligned with the patch grid
```

The forward API remains a dictionary. Diffusion trainers/samplers expecting a
tensor must read `result['output']`. During training, add
`regularization_weight * result['reg_info']['reg_loss']` to the appropriate
diffusion objective; the model does not add it automatically. The external
regularization weight is a training hyperparameter. `get_prior_loss()` remains
available separately. Use `model.eval()` for deterministic inference.

The regularizer uses KL divergence of actual mean routing probabilities,
a squared penalty only below `min_expert_usage`, diversity, entropy, and
z-loss on unnormalized timestep/content router logits. The standalone regularizer
accepts `logits=`; without raw logits its z-loss is zero. Local probabilities
are regularized through the effective patch routing, not treated as raw logits.

Timesteps may be integral or fractional and must be finite in `[0, 1000)`.
`n_experts` need not divide 1,000 or `n_basis`. Existing square image/patch model
configurations and the legacy three-channel CFG behavior are retained.

## Compatibility

The implementation is `AoE-DiT.py`, with `AoE_DiT`, `AoE_DiT_*`
factory functions, and `AoE_DiT_models` keys such as `AoE-DiT-B/2`.
`aoe_dit.py` is a thin import adapter because Python import statements cannot
contain hyphens; keep using `from aoe_dit import AoE_DiT`.
The former `ar_dit` imports and `AR_DiT*` names remain available as
compatibility aliases. This rename does not change model behavior or
state-dictionary parameter names.


- Module parameter names and shapes are preserved for an otherwise identical
  configuration. Existing AR-DiT state dictionaries can still load strictly,
  but spatial routing and output behavior change intentionally; old training
  results will not reproduce exactly.
- `load_dit_state_dict()` expands ordinary DiT linear weights over the bases.
- `spatial_coeffs` now describes the **effective patch grid**, not the old
  oversized image map. Visualization code should resize it to image resolution.
- MixedLinear raises on incompatible batch/spatial shapes instead of averaging
  away spatial information or dropping samples.
- adaLN-Zero and final zero initialization follow the original DiT ordering.
  A newly initialized model predicts zero until its output projection learns.

## Tests

From this repository directory:

```bash
python -m pip install torch timm numpy pytest
python -m pytest -q
```

Validated on macOS CPU with Python 3.14.2, PyTorch 2.15.0, torchvision 0.29.2,
timm 1.0.31, NumPy 2.5.5, and pytest 9.2.0. Tests cover routing, patch alignment,
sample independence in evaluation, gradients, initialization, expert counts,
regularization, and CFG. Full dataset training and generation quality are not
benchmarked by these small-model regressions.

## References

- [Original DiT initialization and CFG](https://github.com/facebookresearch/DiT/blob/main/models.py)
- [PyTorch adaptive average pooling](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.adaptive_avg_pool2d.html)
- [PyTorch KL divergence input contract](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.kl_div.html)
- [ST-MoE router z-loss](https://arxiv.org/html/2202.08906v2#S3.SS3)
