"""
Enhanced Latent Diffusion Model for FITMI
Core diffusion model with enhanced conditioning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Optional, Tuple, List
import numpy as np

class EnhancedLatentDiffusionModel(nn.Module):
    """
    Enhanced Latent Diffusion Model for Virtual Try-On
    
    Implements the core diffusion process with enhanced conditioning
    for garment-person integration
    """
    
    def __init__(
        self,
        image_size: int = 512,
        latent_dim: int = 4,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear"
    ):
        super().__init__()
        
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.num_timesteps = num_timesteps
        
        # Register noise schedule
        betas = self._get_beta_schedule(beta_start, beta_end, num_timesteps, beta_schedule)
        self.register_buffer("betas", betas)
        
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", 
                           F.pad(alphas_cumprod[:-1], (1, 0), value=1.0))
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", 
                           torch.sqrt(1.0 - alphas_cumprod))
        
        # Posterior variance
        posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

        self.register_buffer("posterior_variance", posterior_variance)
        
        # U-Net backbone
        self.unet = EnhancedUNet(
            in_channels=latent_dim,
            out_channels=latent_dim,
            model_channels=320,
            num_res_blocks=2,
            attention_resolutions=[4, 2, 1],
            dropout=0.1,
            channel_mult=[1, 2, 4, 4],
            num_heads=8,
            use_scale_shift_norm=True,
            resblock_updown=True
        )
        
        # VAE components (simplified)
        self.vae_encoder = VAEEncoder(latent_dim=latent_dim)
        self.vae_decoder = VAEDecoder(latent_dim=latent_dim)
        
    def _get_beta_schedule(
        self, 
        beta_start: float, 
        beta_end: float, 
        num_timesteps: int, 
        schedule: str
    ) -> torch.Tensor:
        """Get noise schedule"""
        if schedule == "linear":
            return torch.linspace(beta_start, beta_end, num_timesteps)
        elif schedule == "cosine":
            s = 0.008
            steps = num_timesteps + 1
            x = torch.linspace(0, num_timesteps, steps)
            alphas_cumprod = torch.cos(((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clamp(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown beta schedule: {schedule}")
    
    def vae_encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode image to latent space"""
        return self.vae_encoder(x)
    
    def vae_decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to image space"""
        return self.vae_decoder(z)
    
    def q_sample(
        self, 
        x_start: torch.Tensor, 
        t: torch.Tensor, 
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward diffusion process - add noise to clean image"""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_losses(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        garment_embeddings: torch.Tensor,
        emasc_features: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Compute training losses"""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        # Forward process
        x_noisy = self.q_sample(x_start, t, noise)
        
        # Predict noise
        predicted_noise = self.unet(
            x_noisy, 
            t, 
            context=garment_embeddings,
            emasc_features=emasc_features
        )
        
        # Loss
        loss = F.mse_loss(predicted_noise, noise)
        
        return {
            "diffusion_loss": loss,
            "predicted_noise": predicted_noise,
            "target_noise": noise
        }
    
    def forward(
        self,
        person_latent: torch.Tensor,
        garment_embeddings: torch.Tensor,
        emasc_features: torch.Tensor,
        timestep: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass for training"""
        batch_size = person_latent.shape[0]
        device = person_latent.device
        
        # Sample random timestep if not provided
        if timestep is None:
            timestep = torch.randint(0, self.num_timesteps, (batch_size,), device=device)
        
        # Compute losses
        losses = self.p_losses(
            person_latent,
            timestep,
            garment_embeddings,
            emasc_features
        )
        
        return losses["predicted_noise"]
    
    @torch.no_grad()
    def sample(
        self,
        person_latent: torch.Tensor,
        garment_embeddings: torch.Tensor,
        emasc_features: torch.Tensor,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5
    ) -> torch.Tensor:
        """Sample from the model (DDIM sampling)"""
        batch_size = person_latent.shape[0]
        device = person_latent.device
        
        # Create sampling schedule
        timesteps = self._get_sampling_timesteps(num_inference_steps, device)
        
        # Start from noise
        x = torch.randn_like(person_latent)
        
        for i, t in enumerate(timesteps):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            
            # Unconditional prediction
            noise_pred_uncond = self.unet(
                x, 
                t_batch,
                context=torch.zeros_like(garment_embeddings),
                emasc_features=torch.zeros_like(emasc_features)
            )
            
            # Conditional prediction
            noise_pred_cond = self.unet(
                x, 
                t_batch,
                context=garment_embeddings,
                emasc_features=emasc_features
            )
            
            # Classifier-free guidance
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
            
            # DDIM step
            x = self._ddim_step(x, noise_pred, t, timesteps, i)
        
        return x
    
    def _get_sampling_timesteps(self, num_steps: int, device: torch.device) -> torch.Tensor:
        """Get timesteps for sampling"""
        timesteps = torch.linspace(self.num_timesteps - 1, 0, num_steps, device=device)
        return timesteps.long()
    
    def _ddim_step(
        self, 
        x: torch.Tensor, 
        noise_pred: torch.Tensor, 
        t: int, 
        timesteps: torch.Tensor, 
        step_idx: int
    ) -> torch.Tensor:
        """Single DDIM denoising step"""
        alpha_prod_t = self.alphas_cumprod[t]
        
        if step_idx == len(timesteps) - 1:
            alpha_prod_t_prev = torch.tensor(1.0)
        else:
            alpha_prod_t_prev = self.alphas_cumprod[timesteps[step_idx + 1]]
        
        beta_prod_t = 1 - alpha_prod_t
        
        # Predict x_0
        pred_x0 = (x - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5
        
        # Compute x_{t-1}
        pred_x_prev = (
            alpha_prod_t_prev ** 0.5 * pred_x0 +
            (1 - alpha_prod_t_prev) ** 0.5 * noise_pred
        )
        
        return pred_x_prev

class EnhancedUNet(nn.Module):
    """Enhanced U-Net with cross-attention for conditioning"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        model_channels: int,
        num_res_blocks: int,
        attention_resolutions: List[int],
        dropout: float = 0.0,
        channel_mult: List[int] = [1, 2, 4, 8],
        num_heads: int = 8,
        use_scale_shift_norm: bool = True,
        resblock_updown: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.num_heads = num_heads
        
        # Time embedding
        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # Input projection
        self.input_blocks = nn.ModuleList([
            nn.Conv2d(in_channels, model_channels, 3, padding=1)
        ])
        
        # Encoder blocks
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        use_scale_shift_norm=use_scale_shift_norm
                    )
                ]
                ch = mult * model_channels
                
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(ch, num_heads=num_heads)
                    )
                
                self.input_blocks.append(nn.Sequential(*layers))
                input_block_chans.append(ch)
            
            if level != len(channel_mult) - 1:
                self.input_blocks.append(Downsample(ch, resblock_updown))
                input_block_chans.append(ch)
                ds *= 2
        
        # Middle block
        self.middle_block = nn.Sequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                use_scale_shift_norm=use_scale_shift_norm
            ),
            AttentionBlock(ch, num_heads=num_heads),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                use_scale_shift_norm=use_scale_shift_norm
            )
        )
        
        # Decoder blocks
        self.output_blocks = nn.ModuleList()
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        use_scale_shift_norm=use_scale_shift_norm
                    )
                ]
                ch = mult * model_channels
                
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(ch, num_heads=num_heads)
                    )
                
                if level and i == num_res_blocks:
                    layers.append(Upsample(ch, resblock_updown))
                    ds //= 2
                
                self.output_blocks.append(nn.Sequential(*layers))
        
        # Output
        self.out = nn.Sequential(
            nn.GroupNorm(32, ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_channels, 3, padding=1)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        emasc_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass of Enhanced U-Net"""
        
        # Time embedding
        t_emb = timestep_embedding(timesteps, self.model_channels)
        emb = self.time_embed(t_emb)
        
        # Incorporate EMASC features into time embedding if provided
        if emasc_features is not None:
            # Global average pooling of EMASC features
            emasc_global = F.adaptive_avg_pool2d(emasc_features, 1).flatten(1)
            emasc_proj = nn.Linear(emasc_global.shape[1], emb.shape[1]).to(emb.device)
            emb = emb + emasc_proj(emasc_global)
        
        # Encoder
        hs = []
        h = x
        
        for module in self.input_blocks:
            h = module(h) if not hasattr(module, '__call__') else module(h, emb)
            hs.append(h)
        
        # Middle
        h = self.middle_block[0](h, emb)  # ResBlock
        h = self.middle_block[1](h)       # Attention
        h = self.middle_block[2](h, emb)  # ResBlock
        
        # Decoder
        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = module[0](h, emb)  # ResBlock
            if len(module) > 1:
                h = module[1](h)    # Attention or Upsample
        
        return self.out(h)

# Helper functions and classes

def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings"""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding

class ResBlock(nn.Module):
    """Residual block with time conditioning"""
    
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        dropout: float,
        out_channels: Optional[int] = None,
        use_scale_shift_norm: bool = False
    ):
        super().__init__()
        
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_scale_shift_norm = use_scale_shift_norm
        
        self.in_layers = nn.Sequential(
            nn.GroupNorm(32, channels),
            nn.SiLU(),
            nn.Conv2d(channels, self.out_channels, 3, padding=1)
        )
        
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels if use_scale_shift_norm else self.out_channels)
        )
        
        self.out_layers = nn.Sequential(
            nn.GroupNorm(32, self.out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)
        )
        
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = nn.Conv2d(channels, self.out_channels, 1)
    
    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        
        if self.use_scale_shift_norm:
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = self.out_layers[0](h) * (1 + scale) + shift
            h = self.out_layers[1:](h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        
        return self.skip_connection(x) + h

class AttentionBlock(nn.Module):
    """Self-attention block"""
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        
        self.channels = channels
        self.num_heads = num_heads
        
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj_out = nn.Conv1d(channels, channels, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        
        x_norm = self.norm(x)
        x_flat = x_norm.view(b, c, h * w)
        
        qkv = self.qkv(x_flat)
        q, k, v = qkv.reshape(b * self.num_heads, c // self.num_heads, 3, h * w).unbind(2)
        
        attention = torch.einsum("bchw,bcHW->bhwHW", q, k) * (c // self.num_heads) ** (-0.5)
        attention = attention.softmax(dim=-1)
        
        out = torch.einsum("bhwHW,bcHW->bchw", attention, v)
        out = out.reshape(b, c, h * w)
        out = self.proj_out(out)
        out = out.view(b, c, h, w)
        
        return x + out

class Downsample(nn.Module):
    """Downsampling layer"""
    
    def __init__(self, channels: int, use_conv: bool = True):
        super().__init__()
        
        if use_conv:
            self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        else:
            self.op = nn.AvgPool2d(2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)

class Upsample(nn.Module):
    """Upsampling layer"""
    
    def __init__(self, channels: int, use_conv: bool = True):
        super().__init__()
        
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.Conv2d(channels, channels, 3, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x

class VAEEncoder(nn.Module):
    """Simplified VAE Encoder"""
    
    def __init__(self, latent_dim: int = 4):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, latent_dim, 3, padding=1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

class VAEDecoder(nn.Module):
    """Simplified VAE Decoder"""
    
    def __init__(self, latent_dim: int = 4):
        super().__init__()
        
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_dim, 512, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 3, 3, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)
