import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention
from functools import partial


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#                Mixed Transformer Modules for AR-DiT                           #
#################################################################################

class MixedLinear(nn.Module):
    """
    Linear layer with multiple expert basis weights that can be mixed using coefficients.
    Optimized implementation for better performance.
    """
    def __init__(self, in_features, out_features, bias=True, n_basis=4):
        super().__init__()
        self.n_basis = n_basis
        self.in_features = in_features
        self.out_features = out_features
        
        # Initialize basis weights and biases
        self.weight = nn.Parameter(
            torch.randn(n_basis, out_features, in_features),
            requires_grad=True
        )
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(n_basis, out_features), requires_grad=True)
        else:
            self.register_parameter('bias', None)
        
        self._init_weights()
    
    def _init_weights(self):
        # Initialize each basis weight using xavier initialization
        for i in range(self.n_basis):
            nn.init.xavier_uniform_(self.weight[i])
            if self.bias is not None:
                bound = 1 / math.sqrt(self.in_features)
                nn.init.uniform_(self.bias[i], -bound, bound)
    
    def forward(self, x, coeffs):
        """
        Forward pass with coefficient mixing - optimized for all coefficient types.
        
        Args:
            x: Input tensor [B, ..., in_features]
            coeffs: Mixing coefficients. Can be:
                   - Global coefficients [n_basis] 
                   - Batch-specific coefficients [B, n_basis]
                   - Spatial coefficients [B, n_basis, H, W]
        """
        orig_x_shape = x.shape
        
        # Handle global coefficients (1D) - simplest case
        if coeffs.dim() == 1:  # [n_basis]
            # Vectorized weight combining
            weight_combined = (coeffs[:, None, None] * self.weight).sum(0)
            
            if self.bias is not None:
                bias_combined = (coeffs[:, None] * self.bias).sum(0)
                return F.linear(x, weight_combined, bias_combined)
            else:
                return F.linear(x, weight_combined, None)
        
        # Handle batch-specific coefficients (2D) - [B, n_basis]
        elif coeffs.dim() == 2:
            B = coeffs.shape[0]
            
            # For the common case where batch dimension is first
            if x.shape[0] == B:
                # Efficiently combine weights for each batch element using broadcasting
                # Shape manipulations to enable broadcasting:
                # coeffs: [B, n_basis, 1, 1] * weight: [1, n_basis, out, in]
                coeffs_expanded = coeffs.view(B, self.n_basis, 1, 1)
                weight_expanded = self.weight.unsqueeze(0)
                
                # Combine basis weights - result is [B, out, in]
                weight_per_sample = (coeffs_expanded * weight_expanded).sum(1)
                
                # For bias
                if self.bias is not None:
                    # coeffs: [B, n_basis, 1] * bias: [1, n_basis, out]
                    bias_expanded = self.bias.unsqueeze(0)
                    bias_per_sample = (coeffs.unsqueeze(-1) * bias_expanded).sum(1)
                    
                    # Custom implementation of batched linear
                    if len(orig_x_shape) == 2:  # [B, in]
                        return torch.bmm(x.unsqueeze(1), weight_per_sample.transpose(1, 2)).squeeze(1) + bias_per_sample
                    elif len(orig_x_shape) == 3:  # [B, L, in]
                        return torch.bmm(x.reshape(B, -1, self.in_features), 
                                        weight_per_sample.transpose(1, 2)).reshape(B, -1, self.out_features) + bias_per_sample.unsqueeze(1)
                else:
                    # Custom implementation of batched linear without bias
                    if len(orig_x_shape) == 2:  # [B, in]
                        return torch.bmm(x.unsqueeze(1), weight_per_sample.transpose(1, 2)).squeeze(1)
                    elif len(orig_x_shape) == 3:  # [B, L, in]
                        return torch.bmm(x.reshape(B, -1, self.in_features), 
                                        weight_per_sample.transpose(1, 2)).reshape(B, -1, self.out_features)
            
            # Fall back to per-sample processing if shapes don't align
            else:
                results = []
                for b in range(B):
                    weight_combined = (coeffs[b:b+1, :, None, None] * self.weight).sum(1)
                    if self.bias is not None:
                        bias_combined = (coeffs[b:b+1, :, None] * self.bias).sum(1)
                        results.append(F.linear(x[b:b+1], weight_combined.squeeze(0), bias_combined.squeeze(0)))
                    else:
                        results.append(F.linear(x[b:b+1], weight_combined.squeeze(0), None))
                return torch.cat(results, dim=0)
        
        # Handle spatial coefficients (4D) - [B, n_basis, H, W]
        elif coeffs.dim() == 4:
            B, _, H, W = coeffs.shape
            
            # Check if input is in sequence format [B, L, D]
            if len(orig_x_shape) == 3 and orig_x_shape[0] == B:
                L = orig_x_shape[1]
                
                # Check if sequence length matches spatial dimensions
                if H * W == L:
                    # Reshape coefficients to sequence format: [B, L, n_basis]
                    coeffs_seq = coeffs.view(B, self.n_basis, L).permute(0, 2, 1)
                    
                    # Initialize output
                    output = torch.zeros(B, L, self.out_features, device=x.device, dtype=x.dtype)
                    
                    # Use batch matrix multiplication for efficiency
                    for b in range(B):
                        for i in range(self.n_basis):
                            # Get coefficient for this basis across all positions: [L, 1]
                            basis_coeff = coeffs_seq[b, :, i:i+1]
                            # Apply this basis to all positions: [L, out]
                            basis_output = F.linear(x[b], self.weight[i])
                            # Scale by coefficient: [L, out]
                            output[b] += basis_coeff * basis_output
                    
                    # Add bias if needed
                    if self.bias is not None:
                        for b in range(B):
                            for i in range(self.n_basis):
                                # Add bias for each basis, scaled by coefficient at each position
                                output[b] += coeffs_seq[b, :, i:i+1] * self.bias[i]
                    
                    return output
                
                # If dimensions don't match, fall back to global coefficients
                else:
                    avg_coeffs = coeffs.mean(dim=[2, 3])  # [B, n_basis]
                    return self.forward(x, avg_coeffs)
            
            # If input isn't in expected format, fall back to global coefficients
            else:
                avg_coeffs = coeffs.mean(dim=[2, 3])  # [B, n_basis]
                return self.forward(x, avg_coeffs)
        
        else:
            raise ValueError(f"Unsupported coefficient shape: {coeffs.shape}")


class MixedAttention(nn.Module):
    """
    Multi-head attention with multiple expert basis weights.
    """
    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            attn_drop=0.,
            proj_drop=0.,
            n_basis=4
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dim = dim
        self.n_basis = n_basis
        
        # QKV projection with basis weights
        self.qkv = MixedLinear(dim, dim * 3, bias=qkv_bias, n_basis=n_basis)
        
        self.attn_drop = nn.Dropout(attn_drop)
        
        # Output projection with basis weights
        self.proj = MixedLinear(dim, dim, n_basis=n_basis)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, coeffs):
        B, N, C = x.shape
        
        # Generate QKV matrices using the mixed linear layer
        qkv = self.qkv(x, coeffs)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        
        # Attention calculation
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention and reshape
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        
        # Final projection
        x = self.proj(x, coeffs)
        x = self.proj_drop(x)
        
        return x


class MixedMlp(nn.Module):
    """
    MLP with multiple expert basis weights.
    """
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.GELU,
            drop=0.,
            n_basis=4
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        
        self.n_basis = n_basis
        self.fc1 = MixedLinear(in_features, hidden_features, n_basis=n_basis)
        self.act = act_layer()
        self.fc2 = MixedLinear(hidden_features, out_features, n_basis=n_basis)
        self.drop = nn.Dropout(drop)

    def forward(self, x, coeffs):
        x = self.fc1(x, coeffs)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x, coeffs)
        x = self.drop(x)
        return x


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
#                               AR-DiT Blocks                                   #
#################################################################################

class MixedDiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning
    and multiple expert basis weights.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, n_basis=4, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = MixedAttention(hidden_size, num_heads=num_heads, qkv_bias=True, n_basis=n_basis)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = MixedMlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, n_basis=n_basis)
        
        # AdaLN modulation layers (from DiT)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
        
        # Initialize to zero (following DiT)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
    
    def forward(self, x, c, coeffs):
        # Get modulation parameters from conditioning
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        # Apply attention with modulation and gating
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), coeffs)
        
        # Apply MLP with modulation and gating
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp), coeffs)
        
        return x


class AdaptiveExpertFusion(nn.Module):
    """
    Learnable fusion of timestep and content coefficients.
    """
    def __init__(self, n_basis=4, fusion_hidden_size=32):
        super().__init__()
        # Learn how to combine the two sources of coefficients
        self.fusion_network = nn.Sequential(
            nn.Linear(n_basis * 2, fusion_hidden_size),
            nn.SiLU(),
            nn.Linear(fusion_hidden_size, 2)
        )
        # Initialize to equal weighting
        with torch.no_grad():
            self.fusion_network[-1].bias.fill_(0.0)
        
    def forward(self, timestep_coeffs, content_coeffs):
        B = timestep_coeffs.shape[0]
        
        # Concatenate coefficients for the fusion network
        combined = torch.cat([timestep_coeffs, content_coeffs], dim=1)
        # Get fusion weights
        fusion_weights = F.softmax(self.fusion_network(combined), dim=1)  # [B, 2]
        
        # Weighted combination of coefficients
        mixed_coeffs = (
            fusion_weights[:, 0:1] * timestep_coeffs + 
            fusion_weights[:, 1:2] * content_coeffs
        )
        
        # Normalize
        return mixed_coeffs / (mixed_coeffs.sum(dim=1, keepdim=True) + 1e-6)


class EfficientContentProcessor(nn.Module):
    """
    Optimized content processor with depthwise separable convolutions.
    """
    def __init__(self, in_channels, hidden_size, n_basis=4):
        super().__init__()
        # More efficient architecture using depthwise separable convolutions
        self.content_processor = nn.Sequential(
            # Depthwise + pointwise convolution (more efficient than standard conv)
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),
            nn.Conv2d(in_channels, hidden_size // 4, kernel_size=1),
            nn.BatchNorm2d(hidden_size // 4),
            nn.SiLU(),  # SiLU (Swish) typically performs better than ReLU
            
            # Second depthwise separable convolution
            nn.Conv2d(hidden_size // 4, hidden_size // 4, kernel_size=3, padding=1, groups=hidden_size // 4),
            nn.Conv2d(hidden_size // 4, hidden_size // 4, kernel_size=1),
            nn.BatchNorm2d(hidden_size // 4),
            nn.SiLU(),
            
            # Global pooling and MLP head
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.1),  # Add dropout for regularization
            nn.Linear(hidden_size // 4, hidden_size // 8),
            nn.SiLU(),
            nn.Linear(hidden_size // 8, n_basis)
        )
    
    def forward(self, x):
        return self.content_processor(x)


class OptimizedSpatialCoefficientGenerator(nn.Module):
    """
    Optimized spatially-varying coefficient generator with U-Net style architecture.
    """
    def __init__(self, in_channels, hidden_size, timestep_channels, n_basis=4):
        super().__init__()
        # More efficient feature extractor with skip connections
        h_dim = hidden_size // 4  # Base feature dimension
        
        # Encoder blocks with skip connections
        # Encoder block 1
        self.enc1 = nn.Sequential(
            # Depthwise separable convolution
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),
            nn.Conv2d(in_channels, h_dim, kernel_size=1),
            nn.BatchNorm2d(h_dim),
            nn.SiLU(),
        )
        
        # Encoder block 2 (with downsampling)
        self.enc2 = nn.Sequential(
            nn.Conv2d(h_dim, h_dim, kernel_size=3, padding=1, groups=h_dim),
            nn.Conv2d(h_dim, h_dim*2, kernel_size=1),
            nn.BatchNorm2d(h_dim*2),
            nn.SiLU(),
            nn.MaxPool2d(2)  # Downsample
        )
        
        # Process timestep embeddings
        self.timestep_processor = nn.Sequential(
            nn.Linear(timestep_channels, h_dim*2),
            nn.SiLU(),
            nn.Linear(h_dim*2, h_dim*2)
        )
        
        # Middle block - combines timestep and image features
        self.middle = nn.Sequential(
            nn.Conv2d(h_dim*2 + h_dim*2, h_dim*2, kernel_size=3, padding=1),
            nn.BatchNorm2d(h_dim*2),
            nn.SiLU(),
        )
        
        # Decoder block with skip connection
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(h_dim*2 + h_dim, h_dim, kernel_size=4, stride=2, padding=1),  # Upsample and combine
            nn.BatchNorm2d(h_dim),
            nn.SiLU(),
        )
        
        # Final output layer
        self.final = nn.Sequential(
            nn.Conv2d(h_dim, h_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(h_dim),
            nn.SiLU(),
            nn.Conv2d(h_dim, n_basis, kernel_size=1)
        )
    
    def forward(self, x, t_emb):
        """
        Generate spatially-varying coefficients using U-Net style architecture with skip connections.
        
        Args:
            x: Input images [B, C, H, W]
            t_emb: Timestep embeddings [B, D]
            
        Returns:
            Spatial coefficients [B, n_basis, H, W]
        """
        # Extract features with skip connections
        B = x.shape[0]
        
        # Encoder path
        skip1 = self.enc1(x)  # First feature level
        enc2 = self.enc2(skip1)  # Downsampled features
        
        # Process timestep embeddings
        t_processed = self.timestep_processor(t_emb)  # [B, h_dim*2]
        
        # Expand timestep embeddings to spatial dimensions
        H, W = enc2.shape[2:]
        t_spatial = t_processed.view(B, -1, 1, 1).expand(-1, -1, H, W)
        
        # Combine features and timestep information at the bottleneck
        middle = self.middle(torch.cat([enc2, t_spatial], dim=1))
        
        # Decoder path with skip connections
        # Upsample and concatenate with skip connection
        dec1 = self.dec1(torch.cat([
            # Upsample middle features to match skip1 spatial dimensions 
            F.interpolate(middle, size=skip1.shape[2:], mode='bilinear', align_corners=False),
            skip1
        ], dim=1))
        
        # Final spatial logits
        spatial_logits = self.final(dec1)
        
        # Apply softmax along the basis dimension
        spatial_coeffs = F.softmax(spatial_logits, dim=1)
        
        return spatial_coeffs


class EnhancedExpertRegularizer(nn.Module):
    """
    Enhanced regularization for better expert utilization and specialization.
    Implements multiple regularization strategies to ensure efficient use of experts.
    """
    def __init__(self, n_basis=4, min_usage=0.1, diversity_weight=1.0, balance_weight=1.0, 
                 entropy_weight=0.1, z_loss_weight=0.001):
        super().__init__()
        self.n_basis = n_basis
        self.min_usage = min_usage
        self.diversity_weight = diversity_weight
        self.balance_weight = balance_weight
        self.entropy_weight = entropy_weight
        self.z_loss_weight = z_loss_weight
    
    def forward(self, coeffs):
        """
        Calculate enhanced regularization losses for better expert utilization.
        
        Args:
            coeffs: Coefficients. Can be:
                   - Global coefficients [B, n_basis]
                   - Spatial coefficients [B, n_basis, H, W]
                   
        Returns:
            Dictionary of regularization losses and metrics
        """
        if coeffs.dim() == 2:  # Global coefficients [B, n_basis]
            B = coeffs.shape[0]
            
            # 1. Load Balancing - ensure experts are used equally across batch
            # Calculate mean usage across batch
            mean_usage = coeffs.mean(0)  # [n_basis]
            
            # Use KL divergence for better balancing (from Switch Transformer)
            target_usage = torch.ones_like(mean_usage) / self.n_basis
            balance_loss = F.kl_div(
                F.log_softmax(mean_usage.unsqueeze(0), dim=-1),
                target_usage.unsqueeze(0),
                reduction='batchmean'
            ) * self.balance_weight
            
            # 2. Minimum Usage - ensure no expert is neglected
            # More smooth version using softplus instead of ReLU
            below_threshold = F.softplus(self.min_usage - mean_usage)
            min_usage_loss = below_threshold.sum()
            
            # 3. Z-Loss - prevent large logits (from Switch Transformer/GShard)
            # This stabilizes training by preventing extreme routing decisions
            z_loss = self.z_loss_weight * torch.mean(torch.square(torch.logsumexp(coeffs, dim=-1)))
            
            # 4. Batch Diversity - encourage different samples to use different experts
            batch_diversity = 0
            if B > 1:
                # Calculate cosine similarity between different batch elements
                norm_coeffs = F.normalize(coeffs, p=2, dim=1)
                sim_matrix = torch.mm(norm_coeffs, norm_coeffs.transpose(0, 1))
                
                # Mask out self-similarities
                mask = torch.eye(B, device=coeffs.device)
                sim_matrix = sim_matrix * (1 - mask)
                
                # Average similarity (lower is better)
                batch_diversity = sim_matrix.sum() / (B * (B - 1) + 1e-8)
            
            diversity_loss = batch_diversity * self.diversity_weight
            
            # 5. Entropy Loss - encourage confidence in expert selection
            # Add small epsilon to prevent log(0)
            entropy = -(coeffs * torch.log(coeffs + 1e-10)).sum(1).mean() * self.entropy_weight
            
            # Total regularization loss
            total_loss = balance_loss + min_usage_loss + diversity_loss + entropy + z_loss
            
            return {
                'reg_loss': total_loss,
                'balance_loss': balance_loss,
                'min_usage_loss': min_usage_loss,
                'diversity_loss': diversity_loss,
                'entropy': entropy,
                'z_loss': z_loss,
                'expert_usage': mean_usage.detach(),
                'usage_std': mean_usage.std().detach()
            }
            
        elif coeffs.dim() == 4:  # Spatial coefficients [B, n_basis, H, W]
            B, K, H, W = coeffs.shape
            
            # Calculate mean usage across batch and spatial dimensions
            mean_usage = coeffs.mean(dim=[0, 2, 3])  # [n_basis]
            
            # More effective load balancing using KL divergence
            target_usage = torch.ones_like(mean_usage) / self.n_basis
            balance_loss = F.kl_div(
                F.log_softmax(mean_usage.unsqueeze(0), dim=-1),
                target_usage.unsqueeze(0),
                reduction='batchmean'
            ) * self.balance_weight
            
            # Smooth minimum usage penalty
            below_threshold = F.softplus(self.min_usage - mean_usage)
            min_usage_loss = below_threshold.sum()
            
            # Spatial diversity - vectorized implementation for efficiency
            spatial_diversity = 0
            
            # Reshape to [B, n_basis, H*W]
            flattened = coeffs.view(B, K, -1)
            
            # Randomly sample spatial positions to avoid expensive full correlation
            # This makes spatial diversity calculation more efficient for large spatial dims
            num_positions = min(100, H*W)  # Cap number of positions we analyze
            if H*W > num_positions:
                # Random indices
                indices = torch.randperm(H*W, device=coeffs.device)[:num_positions]
                sampled = flattened[:, :, indices]  # [B, K, num_positions]
            else:
                sampled = flattened
            
            # Compute spatial correlation efficiently using batch operations
            # [B, num_positions, K] @ [B, K, num_positions] -> [B, num_positions, num_positions]
            for b in range(B):
                norm_flat = F.normalize(sampled[b].transpose(0, 1), p=2, dim=1)  # [num_positions, K]
                correlations = torch.mm(norm_flat, norm_flat.transpose(0, 1))  # [num_positions, num_positions]
                
                # Mask out self-correlations 
                mask = torch.eye(correlations.size(0), device=correlations.device)
                masked_corr = correlations * (1 - mask)
                
                # Compute mean - vectorized
                if correlations.size(0) > 1:
                    spatial_diversity += masked_corr.sum() / (correlations.size(0) * (correlations.size(0) - 1) + 1e-8)
            
            spatial_diversity = spatial_diversity / B  # Average over batch
            diversity_loss = spatial_diversity * self.diversity_weight
            
            # Z-Loss to prevent extreme routing values
            z_loss = self.z_loss_weight * torch.mean(torch.square(torch.logsumexp(coeffs.view(B, K, -1), dim=1)))
            
            # Entropy Loss - for confidence in routing decisions
            # First reshape to [B*H*W, K] for entropy calculation
            coeffs_flat = coeffs.permute(0, 2, 3, 1).reshape(-1, K)
            entropy = -(coeffs_flat * torch.log(coeffs_flat + 1e-10)).sum(1).mean() * self.entropy_weight
            
            # Total regularization loss
            total_loss = balance_loss + min_usage_loss + diversity_loss + entropy + z_loss
            
            return {
                'reg_loss': total_loss,
                'balance_loss': balance_loss,
                'min_usage_loss': min_usage_loss,
                'diversity_loss': diversity_loss,
                'entropy': entropy,
                'z_loss': z_loss,
                'expert_usage': mean_usage.detach(),
                'usage_std': mean_usage.std().detach(),
                'spatial_diversity': spatial_diversity.detach()
            }
        else:
            raise ValueError(f"Unsupported coefficient shape: {coeffs.shape}")


class FinalLayer(nn.Module):
    """
    The final layer of AR-DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels, n_basis=4):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = MixedLinear(hidden_size, patch_size * patch_size * out_channels, bias=True, n_basis=n_basis)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        
        # Initialize to zero (following DiT)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        
        # Initialize the final linear projections to zero
        with torch.no_grad():
            for i in range(n_basis):
                nn.init.zeros_(self.linear.weight[i])
                if self.linear.bias is not None:
                    nn.init.zeros_(self.linear.bias[i])

    def forward(self, x, c, coeffs):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x, coeffs)
        return x


#################################################################################
#                                 Core AR-DiT Model                             #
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
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=True,
        n_basis=4,
        n_experts=8,
        use_spatial_coeffs=True,
        use_expert_regularization=True,
        min_expert_usage=0.1,
        reg_balance_weight=1.0,
        reg_diversity_weight=0.5
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.n_basis = n_basis
        self.n_experts = n_experts
        self.use_spatial_coeffs = use_spatial_coeffs
        self.use_expert_regularization = use_expert_regularization
        self.num_heads = num_heads
        
        # Patch embedding
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        
        # Timestep and label embedders
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        
        # Positional embedding
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        
        # Efficient content-aware processor (for global coefficients)
        self.content_processor = EfficientContentProcessor(in_channels, hidden_size, n_basis)
        
        # Adaptive fusion module for blending timestep and content coefficients
        self.adaptive_fusion = AdaptiveExpertFusion(n_basis=n_basis)
        
        # Optimized spatial coefficient generator (if enabled)
        if use_spatial_coeffs:
            self.spatial_coeff_generator = OptimizedSpatialCoefficientGenerator(
                in_channels, hidden_size, hidden_size, n_basis
            )
        
        # DiT transformer blocks with expert mixing
        self.blocks = nn.ModuleList([
            MixedDiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, n_basis=n_basis)
            for _ in range(depth)
        ])
        
        # Final layer
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, n_basis)
        
        # Timestep-specific expert embedding (similar to RemixDiT)
        self.n_timesteps = 1000
        self.n_timesteps_per_expert = self.n_timesteps // n_experts
        self.timestep_coefficients = nn.Embedding(n_experts, n_basis)
        
        # Enhanced expert utilization regularizer
        if use_expert_regularization:
            self.regularizer = EnhancedExpertRegularizer(
                n_basis=n_basis,
                min_usage=min_expert_usage,
                diversity_weight=reg_diversity_weight,
                balance_weight=reg_balance_weight
            )
        
        # Initialize weights
        self.initialize_weights()
        
        # Initialize timestep coefficients with prior
        prior = torch.eye(n_basis)
        prior = prior.repeat_interleave(self.timestep_coefficients.weight.shape[0] // n_basis, 0)
        emb_init = torch.randn_like(self.timestep_coefficients.weight)
        prior_strength = 3.0
        emb_init = emb_init + prior * emb_init.std() * prior_strength
        self.timestep_coefficients.weight.data.copy_(emb_init)
    
    def get_prior_loss(self):
        """
        Compute the prior loss for the coefficients.
        """
        prior = torch.eye(self.n_basis, device=self.timestep_coefficients.weight.device)
        prior = prior.repeat_interleave(self.timestep_coefficients.weight.shape[0] // self.n_basis, 0)
        prior = prior.max(1)[1]
        return F.cross_entropy(self.timestep_coefficients.weight, prior, reduction='none')
    
    def initialize_weights(self):
        # Initialize transformer layers
        def _basic_init(module):
            if isinstance(module, nn.Linear):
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
        Forward pass of AR-DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        
        Returns:
            Dictionary containing output tensor and coefficient information
        """
        B = x.shape[0]
        
        # Get timestep-based coefficients
        model_id = t // self.n_timesteps_per_expert
        timestep_coeffs = F.softmax(self.timestep_coefficients(model_id), dim=1)  # [B, n_basis]
        
        # Get content-based coefficients
        content_coeffs = F.softmax(self.content_processor(x), dim=1)  # [B, n_basis]
        
        # Get timestep embeddings for spatial coefficients
        t_emb = self.t_embedder(t)  # [B, D]
        
        # Generate spatial coefficients if enabled
        spatial_coeffs = None
        if self.use_spatial_coeffs:
            spatial_coeffs = self.spatial_coeff_generator(x, t_emb)  # [B, n_basis, H, W]
        
        # Blend coefficients using adaptive expert fusion
        mixed_coeffs = self.adaptive_fusion(timestep_coeffs, content_coeffs)
        global_coeffs = mixed_coeffs  # Already normalized in the fusion module
        
        # Set coeffs to spatial or global based on config
        coeffs = spatial_coeffs if self.use_spatial_coeffs else global_coeffs
        
        # Patch embedding
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        
        # Get conditioning embeddings (time + class)
        y_emb = self.y_embedder(y, self.training)  # (N, D)
        c = t_emb + y_emb  # (N, D)
        
        # Process through transformer blocks
        for block in self.blocks:
            x = block(x, c, coeffs)
        
        # Use global coefficients for final layer (as it operates on the entire sequence)
        final_coeffs = global_coeffs.mean(dim=0)  # [n_basis]
        
        # Final layer and unpatchify
        x = self.final_layer(x, c, final_coeffs)
        output = self.unpatchify(x)
        
        # Calculate regularization losses if enabled
        reg_info = None
        if self.use_expert_regularization and self.training:
            reg_info = self.regularizer(spatial_coeffs if self.use_spatial_coeffs else global_coeffs)
        
        # Create output dictionary
        result = {
            'output': output,
            'timestep_coeffs': timestep_coeffs,
            'content_coeffs': content_coeffs,
            'global_coeffs': global_coeffs,
            'spatial_coeffs': spatial_coeffs,
            'reg_info': reg_info,
        }
        
        return result
    
    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of AR-DiT with classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        result = self.forward(combined, t, y)
        model_out = result['output']
        
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        guided_output = torch.cat([eps, rest], dim=1)
        
        # Update result with guided output
        result['output'] = guided_output
        return result
    
    def load_dit_state_dict(self, state_dict):
        """
        Improved weight loading from the original DiT model, with better error handling and reporting.
        """
        new_state_dict = {}
        
        # Track which keys we've handled
        handled_keys = set()
        unhandled_keys = set()
        
        # First pass: handle non-expert layers directly
        for k, v in state_dict.items():
            # Skip MLP and attention layers that will need special handling
            if any(part in k for part in ['mlp.fc1', 'mlp.fc2', 'attn.qkv', 'attn.proj', 'final_layer.linear']):
                continue
                
            # Copy shared parameters directly
            if k in self.state_dict():
                new_state_dict[k] = v
                handled_keys.add(k)
            else:
                unhandled_keys.add(k)
        
        # Second pass: handle expert layers with improved error handling
        expert_layer_keys = [
            ('mlp.fc1', 'weight'), ('mlp.fc1', 'bias'),
            ('mlp.fc2', 'weight'), ('mlp.fc2', 'bias'),
            ('attn.qkv', 'weight'), ('attn.qkv', 'bias'),
            ('attn.proj', 'weight'), ('attn.proj', 'bias'),
            ('final_layer.linear', 'weight'), ('final_layer.linear', 'bias')
        ]
        
        for k, v in state_dict.items():
            if k in handled_keys:
                continue
                
            # Handle mixed linear layers by expanding weights to all bases
            handled = False
            for part, param_type in expert_layer_keys:
                if part in k and f'.{param_type}' in k:
                    # Determine the target module name in our model
                    target_prefix = k.split(part)[0] + part
                    target_key = target_prefix + f'.{param_type}'
                    
                    if target_key in self.state_dict():
                        target_shape = self.state_dict()[target_key].shape
                        
                        # Handle weights - properly handle shape differences
                        if param_type == 'weight':
                            if len(target_shape) == 3:  # [n_basis, out, in]
                                if part == 'final_layer.linear':
                                    # Special handling for final layer
                                    expanded = v.unsqueeze(0).repeat(self.n_basis, 1, 1)
                                    new_state_dict[target_key] = expanded
                                else:
                                    # Standard expert layers
                                    expanded = v.unsqueeze(0).repeat(self.n_basis, 1, 1)
                                    new_state_dict[target_key] = expanded
                            else:
                                # Skip if shapes don't align
                                print(f"Warning: Shape mismatch for {target_key}. Expected {target_shape}, got {v.shape}")
                                unhandled_keys.add(k)
                                continue
                        
                        # Handle biases
                        elif param_type == 'bias':
                            if len(target_shape) == 2:  # [n_basis, out]
                                expanded = v.unsqueeze(0).repeat(self.n_basis, 1)
                                new_state_dict[target_key] = expanded
                            else:
                                # Skip if shapes don't align
                                print(f"Warning: Shape mismatch for {target_key}. Expected {target_shape}, got {v.shape}")
                                unhandled_keys.add(k)
                                continue
                        
                        handled_keys.add(k)
                        handled = True
                        break
            
            if not handled:
                unhandled_keys.add(k)
        
        # Initialize with prior for timestep coefficients
        prior = torch.eye(self.n_basis, device=self.timestep_coefficients.weight.device)
        prior = prior.repeat_interleave(self.timestep_coefficients.weight.shape[0] // self.n_basis, 0)
        emb_init = torch.randn_like(self.timestep_coefficients.weight)
        prior_strength = 3.0
        emb_init = emb_init + prior * emb_init.std() * prior_strength
        new_state_dict['timestep_coefficients.weight'] = emb_init
        
        # Track model parameters that aren't initialized from DiT
        model_keys = set(self.state_dict().keys())
        uninitialized_keys = model_keys - set(new_state_dict.keys())
        
        # Print detailed loading statistics
        print(f"Loaded DiT weights into AR-DiT model:")
        print(f"• Directly loaded keys: {len(handled_keys)}")
        print(f"• Unhandled source keys: {len(unhandled_keys)}")
        print(f"• Uninitialized target keys: {len(uninitialized_keys)}")
        
        # Log some of the uninitialized keys to help with debugging
        content_aware_keys = [k for k in uninitialized_keys if 'content' in k or 'spatial' in k or 'fusion' in k]
        if content_aware_keys:
            print("\nContent-aware module keys (expected to be initialized randomly):")
            for k in sorted(content_aware_keys)[:5]:  # Show first 5
                print(f"  - {k}")
            if len(content_aware_keys) > 5:
                print(f"  - ... and {len(content_aware_keys) - 5} more")
        
        # Load the state dict
        missing_keys, unexpected_keys = self.load_state_dict(new_state_dict, strict=False)
        
        return missing_keys, unexpected_keys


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
    return AR_DiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def AR_DiT_XL_4(**kwargs):
    return AR_DiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def AR_DiT_L_2(**kwargs):
    return AR_DiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def AR_DiT_B_2(**kwargs):
    return AR_DiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def AR_DiT_S_2(**kwargs):
    return AR_DiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)


# Dictionary of available AR-DiT models
AR_DiT_models = {
    'AR-DiT-XL/2': AR_DiT_XL_2,
    'AR-DiT-XL/4': AR_DiT_XL_4,
    'AR-DiT-L/2': AR_DiT_L_2,
    'AR-DiT-B/2': AR_DiT_B_2,
    'AR-DiT-S/2': AR_DiT_S_2,
}
