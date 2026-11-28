# Verification record

Checked locally on macOS ARM64, Python 3.12, torch 2.9.1. This record describes
observed checks, not expected GPU results.

| Check | Observed result |
| --- | --- |
| CPU tests, 2026-11-29 | **49 passed** |
| Ruff check and formatting | Passed |
| Both shell launchers, `bash -n` | Passed |
| CLI command inventory and profiles | Passed |
| Wheel + source distribution | Built; runtime and upstream LICENSE included |
| Installed-wheel `aoe-dit smoke` | Passed |
| Actual DiT4SR-q download | 6,588,529,984-byte checkpoint present |
| Actual checkpoint BF16 CPU load and LoRA insertion | Passed; 196 target linear layers |
| Full pretrained BF16 CPU expert update, frozen-router backward, and denoising | Passed with synthetic small latents; frozen DiT state unchanged |
| 32 GB / 80 GB CUDA runs | **Not run: no CUDA GPU on this host** |
| SD3.5 VAE/scheduler fetch | **Blocked by gated repository HTTP 401** |
| Real-image quality, convergence and latency | **Not measured** |
| Optional LPIPS | Not executed in this environment |

CPU tests cover exact full-weight/LoRA mixing equivalence, per-image coefficients,
frozen expert invariants, router gradients, checkpoint recomputation contexts,
image/time ablations, checkpoint compatibility and integrity, deterministic task
degradations, rectangular/small-image tile coverage, flow targets, decimal-memory
budget arithmetic and CUDA API boundaries, expert and all-router optimizer resume
equality, actual small VAE caching, and end-to-end nine-policy experiments under
both profiles' rank/batch/accumulation settings with small instances of the real
DiT/VAE architectures. These small architectures have random weights and demonstrate
software contracts only; their images/metrics are not restoration benchmarks.

The [2026-11-29 audit](../docs/end-to-end-verification.md) details the CUDA setup,
budget enforcement, and early failure reporting fixes. CPU BF16 autocast checks
verify mixed-dtype gradients; simulated CUDA calls do not measure physical VRAM.

Evidence:

- `pretrained-import.json`: parameter/buffer bytes of the actual pretrained model.
- `downloaded-dit-provenance.json`: immutable upstream revision and local SHA256.
- `smoke.json`: installed-package two-stage training/reload/sampling result.
- `environment.json`: tested environment and explicit unverified GPU/quality fields.
- `audit-2026-11-29.json`: 49-test audit, both profile workflows, and CUDA boundary scope.
- `pretrained-contract.json`: full pretrained backbone CPU gradient/denoising probe; synthetic latents and experts, no quality or VRAM claim.

Run `aoe-dit preflight` separately on each target GPU after obtaining the gated
components. The experiment commands save actual memory reports and reject budget
violations. Passing an allocator cap is not evidence of better restoration quality.
