# External source and weights

`src/aoe_dit/vendor/dit4sr/{attention.py,transformer_sd3.py}` are copied unchanged from
[Adam-duan/DiT4SR](https://github.com/Adam-duan/DiT4SR/tree/fbd464067b5ab01a3fd5cde9e1439ef052d054e9),
commit `fbd464067b5ab01a3fd5cde9e1439ef052d054e9`.

The upstream **Pi-Lab License 1.0 permits noncommercial use**, with attribution and
redistribution conditions. Its complete text is retained at
`src/aoe_dit/vendor/dit4sr/LICENSE`. The two files also retain their original
Hugging Face Apache-2.0 copyright headers. No new license here overrides upstream conditions.

SHA256 of the copied files:

- `transformer_sd3.py`: `cffe5261348e9e6deb8c52c40a2c614d4bde2fd378d0f5cfc89c168d4fa0fe1a`
- `attention.py`: `db48eae184174d92d89ad42be0c6ebd91a8fe4b695866fb6a73b418a98698265`

Weights are downloaded separately, excluded from Git:

| Component | Repository | Pinned revision |
| --- | --- | --- |
| DiT4SR-q transformer and null-prompt tensors | [acceptee/DiT4SR](https://huggingface.co/acceptee/DiT4SR) | `d8603cec2fee0e8d5a502840b09439f7b168c31c` |
| VAE and flow-matching scheduler | [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) | `b940f670f0eda2d07fbb75229e779da1ad11eb80` |

The SD3.5 repository has its own Stability AI Community License/access conditions.
The user must accept the provider's terms and authenticate their own Hugging Face
account before fetching gated files. This project does not use alternate mirrors
to bypass that requirement. No model or dataset license grants rights to private photos.

Optional LPIPS uses the [authors' implementation](https://github.com/richzhang/PerceptualSimilarity).
Its pretrained AlexNet/LPIPS files are downloaded by the package when requested,
run on CPU, and are not distributed in this source tree.

# Method sources

- [InstructIR](https://arxiv.org/abs/2401.16468): evidence that denoising,
  deblurring, dehazing, and low-light enhancement are established restoration
  tasks. The photo expert bank implements its own synthetic degradation proxies;
  no InstructIR code, data, or weights are imported and no result is transferred.
- [PyTorch grouped convolution](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.conv2d.html)
  and [padding](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.pad.html):
  channel-preserving blur kernels with replicated image borders during data preparation.

- [AirNet encoder](https://github.com/XLearning-SCU/2022-CVPR-AirNet/blob/bedea82f7f7a71f135bcc026fd02ea9f2feaa710/net/encoder.py)
  and [DASR encoder](https://github.com/SYSU-SAIL/DASR/blob/51524af8021c94a502ee002e135867a1b75dc7d0/model/blindsr.py):
  motivation for degradation representation capacity around 1.3M parameters.
  The residual router is independently implemented; no source or weights from
  these repositories are distributed. Their contrastive objectives are not used.
- [Group Normalization](https://arxiv.org/abs/1803.08494) and
  [PyTorch GroupNorm](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GroupNorm.html):
  per-sample normalization for the residual router with small training batches.

- [Remix-DiT paper](https://arxiv.org/abs/2412.05628) and
  [official code](https://github.com/VainF/Remix-DiT): parameter mixing of basis DiTs
  with timestep-conditioned coefficients. The original jointly learns bases and
  mixing coefficients for generation. Frozen task LoRAs, image conditioning and SR
  here are an extension, not a claim to reproduce its experiments.
- [Hugging Face PEFT merging](https://huggingface.co/blog/peft_merging#concatenation-cat):
  exact sums of LoRA products; independently averaging A/B introduces cross terms.
- [PyTorch checkpoint API](https://docs.pytorch.org/docs/2.9/checkpoint.html):
  non-reentrant checkpointing for frozen inputs and gradients through routing.
- [PyTorch memory cap](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.memory.set_per_process_memory_fraction.html):
  allocator scope of the memory limit.
- [PyTorch version compatibility](https://pytorch.org/get-started/previous-versions/):
  torch 2.9.1 / torchvision 0.24.1. The imported architecture retains upstream
  diffusers 0.31.0 and transformers 4.46.3 compatibility.
