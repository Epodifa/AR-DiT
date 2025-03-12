import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                          CNN-Based Expert Block                               #
#################################################################################

class CNNExpertBlock(nn.Module):
    """
    A CNN-based expert block with adaptive modulation based on conditioning.
    """
    def __init__(self, in_channels, hidden_channels, out_channels, expert_index, num_experts):
        super().__init__()
        
        # Diversify expert architecture based on its index
        kernel_size = 3 + 2 * (expert_index % 2)  # Alternating 3 and 5
        dilation = 1 + expert_index % 3  # Varying dilation rates
        
        self.norm1 = nn.BatchNorm2d(in_channels, affine=False)
        self.conv1 = nn.Conv2d(
            in_channels, 
            hidden_channels, 
            kernel_size=kernel_size,
            padding=kernel_size//2 * dilation,
            dilation=dilation
        )
        
        self.norm2 = nn.BatchNorm2d(hidden_channels, affine=False)
        self.conv2 = nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1)
        
        self.shortcut = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        # AdaLN-style modulation parameters
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_channels, 6 * in_channels, bias=True)
        )
        
        # Apply expert-specific initialization
        scale_factor = 0.8 + 0.4 * (expert_index / (num_experts - 1)) if num_experts > 1 else 1.0
        self._init_weights(scale_factor)

    def _init_weights(self, scale_factor):
        """Apply expert-specific initialization to encourage diversity"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.1)
                with torch.no_grad():
                    m.weight.data = m.weight.data * scale_factor
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        # Zero-out modulation layers
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        """
        Forward pass with conditioning.
        x: input features [B, C, H, W]
        c: conditioning embedding [B, D]
        """
        # Get modulation parameters from conditioning
        shift_conv1, scale_conv1, gate_conv1, shift_conv2, scale_conv2, gate_conv2 = self.adaLN_modulation(c).chunk(6, dim=1)
        
        # First conv block with modulation
        h = self.norm1(x)
        h = modulate_conv(h, shift_conv1, scale_conv1)
        h = self.conv1(h)
        h = F.relu(h)
        
        # Second conv block with modulation
        h = self.norm2(h)
        h = modulate_conv(h, shift_conv2, scale_conv2)
        h = self.conv2(h)
        
        # Apply gating and residual connection
        x = x + gate_conv2.unsqueeze(-1).unsqueeze(-1) * h
        
        return x


def modulate_conv(x, shift, scale):
    """Modulate convolutional features with shift and scale parameters."""
    B, C = shift.shape
    shift = shift.view(B, C, 1, 1)
    scale = scale.view(B, C, 1, 1)
    return x * (1 + scale) + shift


#################################################################################
#                        Content-Aware Coefficient Generator                    #
#################################################################################

class ContentCoefficientGenerator(nn.Module):
    """
    Generates mixing coefficients based on image content and timestep.
    """
    def __init__(self, in_channels, hidden_size, num_basis_models, use_spatial=True):
        super().__init__()
        
        self.use_spatial = use_spatial
        
        # Shared feature extraction backbone
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, hidden_size // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_size // 2, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_size),
            nn.ReLU(inplace=True)
        )
        
        # Global coefficient generator
        self.global_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size // 2, num_basis_models)
        )
        
        # Spatial coefficient generator (if enabled)
        if use_spatial:
            self.spatial_head = nn.Sequential(
                nn.Conv2d(hidden_size + hidden_size // 2, hidden_size // 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(hidden_size // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_size // 2, num_basis_models, kernel_size=1)
            )
    
    def forward(self, x, t_emb):
        """
        Generate content-based mixing coefficients.
        x: input image [B, C, H, W]
        t_emb: timestep embedding [B, D]
        """
        # Extract image features
        features = self.feature_extractor(x)
        
        # Get global coefficients
        global_coeffs = self.global_head(features)
        global_coeffs = F.softmax(global_coeffs, dim=1)
        
        if self.use_spatial:
            # Prepare timestep embeddings for spatial processing
            B, C = t_emb.shape
            H, W = features.shape[2:]
            t_spatial = t_emb.view(B, C, 1, 1).expand(B, -1, H, W)
            
            # Generate spatial coefficients
            combined = torch.cat([features, t_spatial], dim=1)
            spatial_logits = self.spatial_head(combined)
            spatial_coeffs = F.softmax(spatial_logits, dim=1)
            
            return global_coeffs, spatial_coeffs
        else:
            return global_coeffs, None


#################################################################################
#                                 Core CNNRemixDiT Model                        #
#################################################################################

class AR_DiT(nn.Module):
    """
    Adaptive Region Diffusion Transformer (AR-DiT) model with expert mixing based on both timestep and content.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=True,
        n_basis=4,
        n_experts=8,
        use_spatial_coeffs=True
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.n_basis = n_basis
        self.n_experts = n_experts
        self.use_spatial_coeffs = use_spatial_coeffs

        # Initial patch embedding
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        
        # Timestep and label embedders
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        
        # Positional embedding
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        
        # Content-aware coefficient generator
        self.coeff_generator = ContentCoefficientGenerator(
            in_channels=in_channels,
            hidden_size=hidden_size,
            num_basis_models=n_basis,
            use_spatial=use_spatial_coeffs
        )
        
        # Expert blocks - one for each basis model
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                CNNExpertBlock(
                    in_channels=hidden_size,
                    hidden_channels=hidden_size * 4,  # Similar to mlp_ratio in DiT
                    out_channels=hidden_size,
                    expert_index=i,
                    num_experts=n_basis
                ) for _ in range(depth)
            ]) for i in range(n_basis)
        ])
        
        # Final layer
        self.final_layer = nn.ModuleList([
            FinalLayer(hidden_size, patch_size, self.out_channels)
            for _ in range(n_basis)
        ])
        
        # Timestep-specific mixing embeddings (from original RemixDiT)
        self.n_timesteps = 1000
        self.n_timesteps_per_expert = self.n_timesteps // n_experts
        self.timestep_coefficients = nn.Embedding(n_experts, n_basis)
        
        # Initialize weights
        self.initialize_weights()
        
        # Initialize timestep coefficients with prior
        prior = torch.eye(n_basis, n_basis)
        prior = prior.repeat_interleave(self.timestep_coefficients.weight.shape[0] // n_basis, 0)
        emb_init = torch.randn_like(self.timestep_coefficients.weight)
        prior_strength = 3.0
        emb_init = emb_init + prior * emb_init.std() * prior_strength
        self.timestep_coefficients.weight.data.copy_(emb_init)
        
    def initialize_weights(self):
        # Initialize transformer layers
        def _basic_init(module):
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

    def get_prior_loss(self):
        """
        Compute the prior loss for the coefficients.
        """
        prior = torch.eye(self.n_basis, device=self.timestep_coefficients.weight.device)
        prior = prior.repeat_interleave(self.timestep_coefficients.weight.shape[0] // self.n_basis, 0)
        prior = prior.max(1)[1]
        return F.cross_entropy(self.timestep_coefficients.weight, prior, reduction='none')

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y):
        """
        Forward pass of CNN-based RemixDiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        """
        # Get timestep-based coefficients
        model_id = t // self.n_timesteps_per_expert
        timestep_coeffs = F.softmax(self.timestep_coefficients(model_id), dim=1)
        
        # Get content-based coefficients
        t_emb_for_content = self.t_embedder(t)
        global_coeffs, spatial_coeffs = self.coeff_generator(x, t_emb_for_content)
        
        # Patch embedding
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        
        # Get conditioning embeddings
        t_emb = self.t_embedder(t)                   # (N, D)
        y_emb = self.y_embedder(y, self.training)    # (N, D)
        c = t_emb + y_emb                            # (N, D)
        
        # Process through expert blocks
        B, N, D = x.shape
        H = W = int(N ** 0.5)
        
        if self.use_spatial_coeffs and spatial_coeffs is not None:
            # Reshape x for spatial processing
            x_spatial = x.transpose(1, 2).view(B, D, H, W)
            
            # For each block depth
            for i in range(len(self.blocks[0])):
                outputs = []
                
                # Process through each expert
                for expert_idx, expert_blocks in enumerate(self.blocks):
                    expert_output = expert_blocks[i](x_spatial, c)
                    outputs.append(expert_output)
                
                # Stack outputs: [B, n_basis, D, H, W]
                stacked_outputs = torch.stack(outputs, dim=1)
                
                # Apply spatial coefficients
                x_spatial = (stacked_outputs * spatial_coeffs.unsqueeze(2)).sum(dim=1)
            
            # Reshape back for final layer
            x = x_spatial.view(B, D, H*W).transpose(1, 2)
            
        else:
            # Process with global coefficients
            for i in range(len(self.blocks[0])):
                outputs = []
                
                # Process through each expert
                for expert_idx, expert_blocks in enumerate(self.blocks):
                    # Reshape for CNN processing
                    x_reshaped = x.transpose(1, 2).view(B, D, H, W)
                    
                    # Process through expert
                    expert_output = expert_blocks[i](x_reshaped, c)
                    
                    # Reshape back
                    expert_output = expert_output.view(B, D, H*W).transpose(1, 2)
                    outputs.append(expert_output)
                
                # Combine expert outputs with global coefficients
                x = torch.zeros_like(x)
                for j, output in enumerate(outputs):
                    coeff = global_coeffs[:, j].view(B, 1, 1)
                    x = x + output * coeff
        
        # Process through final layer
        final_outputs = []
        for i, final in enumerate(self.final_layer):
            final_outputs.append(final(x, c))
        
        # Combine final outputs based on coefficients
        final_x = torch.zeros_like(final_outputs[0])
        for i, output in enumerate(final_outputs):
            coeff = global_coeffs[:, i].view(B, 1, 1)
            final_x = final_x + output * coeff
        
        # Unpatchify to get final image
        final_x = self.unpatchify(final_x)
        
        return final_x

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of CNN-based RemixDiT with classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)


#################################################################################
#                                 FinalLayer                                    #
#################################################################################

class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        
        # Initialize to zero
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.linear.weight, 0)
        nn.init.constant_(self.linear.bias, 0)

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#################################################################################
#                                 Model Configs                                 #
#################################################################################

def AR_DiT_XL_2(**kwargs):
    return AR_DiT(depth=28, hidden_size=1152, patch_size=2, **kwargs)

def AR_DiT_XL_4(**kwargs):
    return AR_DiT(depth=28, hidden_size=1152, patch_size=4, **kwargs)

def AR_DiT_L_2(**kwargs):
    return AR_DiT(depth=24, hidden_size=1024, patch_size=2, **kwargs)

def AR_DiT_B_2(**kwargs):
    return AR_DiT(depth=12, hidden_size=768, patch_size=2, **kwargs)

def AR_DiT_S_2(**kwargs):
    return AR_DiT(depth=12, hidden_size=384, patch_size=2, **kwargs)


# Dictionary of available AR-DiT models
AR_DiT_models = {
    'AR-DiT-XL/2': AR_DiT_XL_2,
    'AR-DiT-XL/4': AR_DiT_XL_4,
    'AR-DiT-L/2': AR_DiT_L_2,
    'AR-DiT-B/2': AR_DiT_B_2,
    'AR-DiT-S/2': AR_DiT_S_2,
}
