"""
Enhanced Mask-Aware Skip Connection (EMASC) Module
Core component of FITMI for improved feature fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

class EMASCModule(nn.Module):
    """
    Enhanced Mask-Aware Skip Connection Module
    
    Implements multi-scale feature fusion with mask-aware attention
    for better garment-person integration in virtual try-on
    """
    
    def __init__(
        self,
        in_channels: int = 4,
        hidden_channels: int = 256,
        num_scales: int = 4,
        attention_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_scales = num_scales
        self.attention_heads = attention_heads
        
        # Multi-scale feature extractors
        self.person_extractors = nn.ModuleList()
        self.garment_extractors = nn.ModuleList()
        self.fusion_layers = nn.ModuleList()
        
        for i in range(num_scales):
            scale_factor = 2 ** i
            
            # Person feature extractor for this scale
            person_extractor = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels // scale_factor, 3, padding=1),
                nn.BatchNorm2d(hidden_channels // scale_factor),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels // scale_factor, hidden_channels // scale_factor, 3, padding=1),
                nn.BatchNorm2d(hidden_channels // scale_factor),
                nn.ReLU(inplace=True)
            )
            self.person_extractors.append(person_extractor)
            
            # Garment feature extractor for this scale
            garment_extractor = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels // scale_factor, 3, padding=1),
                nn.BatchNorm2d(hidden_channels // scale_factor),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels // scale_factor, hidden_channels // scale_factor, 3, padding=1),
                nn.BatchNorm2d(hidden_channels // scale_factor),
                nn.ReLU(inplace=True)
            )
            self.garment_extractors.append(garment_extractor)
            
            # Fusion layer for this scale
            fusion_layer = MaskAwareFusionLayer(
                person_channels=hidden_channels // scale_factor,
                garment_channels=hidden_channels // scale_factor,
                pose_channels=512,  # From pose encoder
                output_channels=hidden_channels // scale_factor,
                attention_heads=attention_heads,
                dropout=dropout
            )
            self.fusion_layers.append(fusion_layer)
        
        # Cross-scale attention
        self.cross_scale_attention = CrossScaleAttention(
            hidden_channels=hidden_channels,
            num_scales=num_scales,
            attention_heads=attention_heads
        )
        
        # Final fusion
        total_channels = sum(hidden_channels // (2 ** i) for i in range(num_scales))
        self.final_fusion = nn.Sequential(
            nn.Conv2d(total_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, 3, padding=1),
            nn.Tanh()
        )
        
        # Residual connection
        self.residual_weight = nn.Parameter(torch.tensor(0.1))
    
    def forward(
        self,
        person_latent: torch.Tensor,
        garment_latent: torch.Tensor,
        mask: torch.Tensor,
        pose_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of EMASC module
        
        Args:
            person_latent: Person image latent [B, C, H, W]
            garment_latent: Garment image latent [B, C, H, W]
            mask: Mask tensor [B, 1, H, W]
            pose_features: Pose features [B, 512, H, W]
            
        Returns:
            Fused features [B, C, H, W]
        """
        batch_size, channels, height, width = person_latent.shape
        
        # Multi-scale processing
        scale_features = []
        
        for i in range(self.num_scales):
            # Downsample inputs for this scale
            scale_factor = 2 ** i
            if scale_factor > 1:
                h_scaled, w_scaled = height // scale_factor, width // scale_factor
                person_scaled = F.interpolate(
                    person_latent, size=(h_scaled, w_scaled), mode='bilinear', align_corners=False
                )
                garment_scaled = F.interpolate(
                    garment_latent, size=(h_scaled, w_scaled), mode='bilinear', align_corners=False
                )
                mask_scaled = F.interpolate(
                    mask, size=(h_scaled, w_scaled), mode='nearest'
                )
                pose_scaled = F.interpolate(
                    pose_features, size=(h_scaled, w_scaled), mode='bilinear', align_corners=False
                )
            else:
                person_scaled = person_latent
                garment_scaled = garment_latent
                mask_scaled = mask
                pose_scaled = pose_features
            
            # Extract features at this scale
            person_feat = self.person_extractors[i](person_scaled)
            garment_feat = self.garment_extractors[i](garment_scaled)
            
            # Fuse features with mask awareness
            fused_feat = self.fusion_layers[i](
                person_feat, garment_feat, mask_scaled, pose_scaled
            )
            
            # Upsample back to original resolution
            if scale_factor > 1:
                fused_feat = F.interpolate(
                    fused_feat, size=(height, width), mode='bilinear', align_corners=False
                )
            
            scale_features.append(fused_feat)
        
        # Cross-scale attention
        attended_features = self.cross_scale_attention(scale_features)
        
        # Concatenate all scale features
        concatenated = torch.cat(attended_features, dim=1)
        
        # Final fusion
        fused_output = self.final_fusion(concatenated)
        
        # Residual connection
        output = person_latent + self.residual_weight * fused_output
        
        return output

class MaskAwareFusionLayer(nn.Module):
    """
    Mask-aware fusion layer for combining person and garment features
    """
    
    def __init__(
        self,
        person_channels: int,
        garment_channels: int,
        pose_channels: int,
        output_channels: int,
        attention_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.person_channels = person_channels
        self.garment_channels = garment_channels
        self.pose_channels = pose_channels
        self.output_channels = output_channels
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=person_channels + garment_channels,
            num_heads=attention_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Mask processing
        self.mask_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, person_channels, 1)
        )
        
        # Pose integration
        self.pose_proj = nn.Conv2d(pose_channels, person_channels, 1)
        
        # Feature fusion
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(
                person_channels + garment_channels + person_channels,  # +person_channels for pose
                output_channels * 2,
                3, padding=1
            ),
            nn.BatchNorm2d(output_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels * 2, output_channels, 3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True)
        )
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Conv2d(output_channels, output_channels, 1),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        person_feat: torch.Tensor,
        garment_feat: torch.Tensor,
        mask: torch.Tensor,
        pose_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of mask-aware fusion layer
        """
        batch_size, _, height, width = person_feat.shape
        
        # Process mask
        mask_feat = self.mask_encoder(mask)
        
        # Apply mask to person features
        masked_person = person_feat * mask_feat
        
        # Project pose features
        pose_proj = self.pose_proj(pose_feat)
        
        # Combine features for attention
        combined_feat = torch.cat([masked_person, garment_feat], dim=1)
        
        # Reshape for attention (flatten spatial dimensions)
        combined_flat = combined_feat.view(
            batch_size, combined_feat.shape[1], -1
        ).permute(0, 2, 1)  # [B, H*W, C]
        
        # Apply attention
        attended_feat, _ = self.attention(
            combined_flat, combined_flat, combined_flat
        )
        
        # Reshape back to spatial
        attended_feat = attended_feat.permute(0, 2, 1).view(
            batch_size, combined_feat.shape[1], height, width
        )
        
        # Split back to person and garment
        person_attended = attended_feat[:, :self.person_channels]
        garment_attended = attended_feat[:, self.person_channels:]
        
        # Concatenate with pose features
        fusion_input = torch.cat([person_attended, garment_attended, pose_proj], dim=1)
        
        # Fuse features
        fused = self.fusion_conv(fusion_input)
        
        # Apply gating
        gate_weights = self.gate(fused)
        gated_output = fused * gate_weights
        
        return gated_output

class CrossScaleAttention(nn.Module):
    """
    Cross-scale attention for multi-scale feature fusion
    """
    
    def __init__(
        self,
        hidden_channels: int,
        num_scales: int,
        attention_heads: int = 8
    ):
        super().__init__()
        
        self.num_scales = num_scales
        self.hidden_channels = hidden_channels
        
        # Scale-specific projections
        self.scale_projections = nn.ModuleList()
        for i in range(num_scales):
            scale_channels = hidden_channels // (2 ** i)
            proj = nn.Conv2d(scale_channels, hidden_channels // num_scales, 1)
            self.scale_projections.append(proj)
        
        # Cross-scale attention
        embed_dim = hidden_channels // num_scales
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=min(attention_heads, embed_dim // 64),
            batch_first=True
        )
        
        # Output projection
        self.output_projections = nn.ModuleList()
        for i in range(num_scales):
            scale_channels = hidden_channels // (2 ** i)
            proj = nn.Conv2d(hidden_channels // num_scales, scale_channels, 1)
            self.output_projections.append(proj)
    
    def forward(self, scale_features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Apply cross-scale attention
        
        Args:
            scale_features: List of features at different scales
            
        Returns:
            List of attended features
        """
        batch_size, _, height, width = scale_features[0].shape
        
        # Project all scales to same dimension
        projected_features = []
        for i, feat in enumerate(scale_features):
            proj_feat = self.scale_projections[i](feat)
            projected_features.append(proj_feat)
        
        # Stack features for attention
        stacked_features = torch.stack(projected_features, dim=1)  # [B, num_scales, C, H, W]
        
        # Reshape for attention
        stacked_flat = stacked_features.view(
            batch_size, self.num_scales, -1
        ).permute(0, 2, 1)  # [B, C*H*W, num_scales]
        
        # Apply cross-scale attention
        attended_flat, _ = self.cross_attention(
            stacked_flat, stacked_flat, stacked_flat
        )
        
        # Reshape back
        attended_features = attended_flat.permute(0, 2, 1).view(
            batch_size, self.num_scales, projected_features[0].shape[1], height, width
        )
        
        # Project back to original dimensions
        output_features = []
        for i in range(self.num_scales):
            feat = attended_features[:, i]
            output_feat = self.output_projections[i](feat)
            output_features.append(output_feat)
        
        return output_features
