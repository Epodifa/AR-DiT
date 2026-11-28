"""Real DiT4SR backend. No replacement UNet and no output-level expert ensemble."""

from pathlib import Path

import torch

from .mixing import mixture


def transformer_class():
    from .vendor.dit4sr.transformer_sd3 import SD3Transformer2DModel

    return SD3Transformer2DModel


def load_transformer(assets, device, dtype):
    folder = Path(assets) / "dit4sr" / "dit4sr_q" / "transformer"
    if not (folder / "diffusion_pytorch_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing pretrained transformer in {folder}; run aoe-dit fetch first")
    model = transformer_class().from_pretrained(
        str(folder),
        torch_dtype=dtype,
        local_files_only=True,
        use_safetensors=True,
    )
    return model.eval().requires_grad_(False).to(device)


def load_vae(assets, device="cpu"):
    from diffusers import AutoencoderKL

    # VAE runs separately, in fp32. It is not resident beside the training transformer.
    vae = AutoencoderKL.from_pretrained(
        str(Path(assets) / "base" / "vae"),
        torch_dtype=torch.float32,
        local_files_only=True,
        use_safetensors=True,
    )
    return vae.eval().requires_grad_(False).to(device)


def load_scheduler(assets):
    from diffusers import FlowMatchEulerDiscreteScheduler

    return FlowMatchEulerDiscreteScheduler.from_pretrained(
        str(Path(assets) / "base" / "scheduler"),
        local_files_only=True,
    )


def predict_velocity(model, noisy, low_resolution, timestep, text, pooled, coefficients):
    batch = noisy.shape[0]
    with mixture(coefficients):
        return model(
            hidden_states=noisy,
            controlnet_image=low_resolution,
            timestep=timestep,
            encoder_hidden_states=text.expand(batch, -1, -1).to(noisy),
            pooled_projections=pooled.expand(batch, -1).to(noisy),
            return_dict=False,
        )[0]


@torch.no_grad()
def encode_image(vae, image):
    latent = vae.encode(image.to(next(vae.parameters()).device) * 2 - 1).latent_dist.mode()
    # Use the posterior mode for repeatable caching/evaluation.
    return (latent - vae.config.shift_factor) * vae.config.scaling_factor


@torch.no_grad()
def decode_latent(vae, latent):
    latent = latent.to(next(vae.parameters()).device, dtype=torch.float32)
    latent = latent / vae.config.scaling_factor + vae.config.shift_factor
    return (vae.decode(latent, return_dict=False)[0].float() / 2 + 0.5).clamp(0, 1)


def tiny_transformer():
    """Small instance of the VENDORED architecture, only for offline contract tests."""
    return transformer_class()(
        sample_size=8,
        patch_size=2,
        in_channels=16,
        num_layers=2,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=32,
        caption_projection_dim=16,
        pooled_projection_dim=16,
        out_channels=16,
        pos_embed_max_size=8,
        dual_attention_layers=(0,),
        qk_norm="rms_norm",
    )
