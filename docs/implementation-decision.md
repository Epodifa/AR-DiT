# Default implementation replacement decision — 2026-11-28

**The new SR package with a frozen task-specific LoRA bank better matches the current goal.** It is therefore adopted as the default implementation at the repository root. This decision compares code paths against the requirements; it does not establish that either model has better restoration quality through measured results.

The agreed goal is to prepare experts for denoising, deblurring, and compression artifact restoration, freeze their weights, and learn mixing coefficients conditioned on the input image and denoising timestep for upsampling. Additional requirements are runnable code and experiment configurations targeting 32GB and 80GB VRAM budgets.

The review covered `AoE-DiT.py`, the import adapter, README, and both test files from the previous implementation at [main commit 75079aa](https://github.com/Epodifa/AoE-DiT/tree/75079aa0c5f95eefcd00a227aedcd47948a00d8c).

| Criterion | Previous shared-basis implementation | New default SR package |
| --- | --- | --- |
| Meaning of an expert | `n_basis` trainable full weight matrices per linear layer; `n_experts` counts timestep intervals | Noise, blur, and JPEG LoRAs on the same pretrained SR backbone |
| Expert freezing procedure | Bases default to `requires_grad=True`; no trainer for task specialization followed by freezing | Train each task adapter, freeze the full bank, then optimize only the router/CNN |
| Input conditioning | In `forward(x,t,y)`, `y` is a class label; content/region routers read the current `x` | The router reads a separate observed LR photo; LR latents provide DiT4SR control conditioning |
| Parameter mixing | Already implemented through global/per-sample effective weights or sums of per-patch linear outputs | Shared weights plus exact sums of LoRA products, without averaging A and B independently |
| Photo upsampling path | A model component predicting at the input latent/image's spatial size; no separate SR pipeline | LR resizing, VAE encoding, conditional flow denoising, decoding, and tile blending |
| Experiment execution | Model, regularization, and routing regression tests | Data degradation/caching, two-stage training and resume, four router ablations, inference, and evaluation |
| Memory budgets | No dedicated 32GB/80GB profiles or measurement path | Rank/batch profiles, checkpointing, GPU allocator caps, preflight, and memory reports |
| Spatial routing | Supports different coefficients per patch | Global coefficients for each image/tile and timestep; no per-patch routing yet |

The previous implementation's mixing is valid: the per-patch sum of linear outputs in `MixedLinear` is equivalent to mixing weights at each position. That code remains useful for spatial routing research. Running the agreed frozen-task-expert SR experiments with it would require additional training, conditioning, and sampling paths.

## Code evidence

- The previous [basis definition](https://github.com/Epodifa/AoE-DiT/blob/75079aa0c5f95eefcd00a227aedcd47948a00d8c/AoE-DiT.py#L20-L90) directly trains `[n_basis,out,in]` weights.
- The previous [model initialization and timestep intervals](https://github.com/Epodifa/AoE-DiT/blob/75079aa0c5f95eefcd00a227aedcd47948a00d8c/AoE-DiT.py#L576-L668) and [forward method](https://github.com/Epodifa/AoE-DiT/blob/75079aa0c5f95eefcd00a227aedcd47948a00d8c/AoE-DiT.py#L739-L817) establish the roles of `n_experts`, `x`, and `y`.
- The previous [`load_dit_state_dict`](https://github.com/Epodifa/AoE-DiT/blob/75079aa0c5f95eefcd00a227aedcd47948a00d8c/AoE-DiT.py#L845-L953) copies general DiT weights into each basis; it does not load experts specialized for distinct restoration tasks.
- The new [expert bank](../src/aoe_dit/mixing.py), [two-stage trainer](../src/aoe_dit/training.py), [LR-conditioned backend](../src/aoe_dit/backend.py), [memory profiles](../src/aoe_dit/config.py), and [inference path](../src/aoe_dit/inference.py) implement the required workflow.

## Validation scope and limitations

Twenty CPU tests cover exact delta mixing, expert immutability, router gradients, input/time ablations, checkpoint recomputation, resume equivalence, tile coverage, and the full experiment path using small instances of the actual DiT/VAE architectures. The actual DiT4SR-q weights were also downloaded and loaded on the CPU in BF16. See the [verification records](../verification/README.md).

Peak GPU memory under the 32GB/80GB budgets, task expert convergence, and real-photo restoration quality remain unverified. The SD3.5 VAE/scheduler requires access approval and authentication for the user's Hugging Face account. No compatible public pretrained task expert bank was obtained; the three LoRAs must be trained with the provided code. The DiT4SR source is subject to noncommercial research terms.

## Compatibility with the previous implementation

`AoE-DiT.py`, `aoe_dit.py`, `ar_dit.py`, and their root-level tests were removed from the default execution path. The old `from aoe_dit import AoE_DiT`, `AR_DiT*`, class-label forward calls, and general DiT checkpoints are incompatible with the new CLI and adapter bank interface. Follow the README's `aoe-dit prepare/train-expert/train-router/infer/experiment` commands for the new workflow.

The previous implementation remains intact in Git history at the pinned commit above. To inspect it in a separate checkout, run:

```bash
git worktree add ../AoE-DiT-shared-basis 75079aa0c5f95eefcd00a227aedcd47948a00d8c
```
