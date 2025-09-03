"""
Textual Inversion Network for FITMI
Learns garment-specific embeddings for improved conditioning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
import math

class TextualInversionNetwork(nn.Module):
    """
    Textual Inversion Network for learning garment representations
    
    Based on the paper's description of enhanced textual inversion
    for virtual try-on conditioning
    """
    
    def __init__(
        self,
        vocab_size: int = 49408,
        embed_dim: int = 768,
        num_tokens: int = 4,
        max_length: int = 77,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_tokens = num_tokens
        self.max_length = max_length
        
        # Learnable embeddings for garment tokens
        self.garment_embeddings = nn.Parameter(
            torch.randn(num_tokens, embed_dim) * 0.02
        )
        
        # Feature extraction from garment images
        self.feature_extractor = self._build_feature_extractor()
        
        # Embedding projection layers
        self.feature_to_embedding = nn.Sequential(
            nn.Linear(2048, embed_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim * num_tokens),
            nn.Tanh()
        )
        
        # Attention mechanism for token fusion
        self.token_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Position encoding
        self.pos_encoding = self._create_position_encoding(max_length, embed_dim)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embed_dim)
        
    def _build_feature_extractor(self) -> nn.Module:
        """Build CNN feature extractor for garment images"""
        return nn.Sequential(
            # Block 1
            nn.Conv2d(4, 64, 3, padding=1),  # 4 channels for latent space
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 64x64 -> 32x32
            
            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32x32 -> 16x16
            
            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16x16 -> 8x8
            
            # Block 4
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 8x8 -> 4x4
            
            # Global pooling
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(512 * 16, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
    
    def _create_position_encoding(self, max_length: int, embed_dim: int) -> torch.Tensor:
        """Create sinusoidal position encoding"""
        pe = torch.zeros(max_length, embed_dim)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float() * 
            (-math.log(10000.0) / embed_dim)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe.unsqueeze(0)  # [1, max_length, embed_dim]
    
    def forward(
        self,
        garment_latent: torch.Tensor,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of textual inversion network
        
        Args:
            garment_latent: Garment latent features [B, C, H, W]
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary containing embeddings and optional attention weights
        """
        batch_size = garment_latent.shape[0]
        device = garment_latent.device
        
        # Extract features from garment
        garment_features = self.feature_extractor(garment_latent)  # [B, 2048]
        
        # Project to embedding space
        projected_embeddings = self.feature_to_embedding(garment_features)  # [B, embed_dim * num_tokens]
        projected_embeddings = projected_embeddings.view(
            batch_size, self.num_tokens, self.embed_dim
        )  # [B, num_tokens, embed_dim]
        
        # Add learnable garment tokens
        garment_tokens = self.garment_embeddings.unsqueeze(0).expand(
            batch_size, -1, -1
        )  # [B, num_tokens, embed_dim]
        
        # Combine projected embeddings with learnable tokens
        combined_embeddings = projected_embeddings + garment_tokens
        
        # Add position encoding
        pos_encoding = self.pos_encoding[:, :self.num_tokens, :].to(device)
        combined_embeddings = combined_embeddings + pos_encoding
        
        # Apply layer normalization
        combined_embeddings = self.layer_norm(combined_embeddings)
        
        # Self-attention for token refinement
        attended_embeddings, attention_weights = self.token_attention(
            combined_embeddings,
            combined_embeddings,
            combined_embeddings
        )
        
        # Residual connection
        final_embeddings = combined_embeddings + attended_embeddings
        final_embeddings = self.layer_norm(final_embeddings)
        
        outputs = {
            "garment_embeddings": final_embeddings,  # [B, num_tokens, embed_dim]
            "projected_embeddings": projected_embeddings,
            "garment_features": garment_features
        }
        
        if return_attention:
            outputs["attention_weights"] = attention_weights
        
        return outputs
    
    def get_text_embeddings(
        self,
        text_tokens: torch.Tensor,
        garment_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Combine text tokens with garment embeddings
        
        Args:
            text_tokens: Text token embeddings [B, seq_len, embed_dim]
            garment_embeddings: Garment embeddings [B, num_tokens, embed_dim]
            
        Returns:
            Combined embeddings [B, seq_len + num_tokens, embed_dim]
        """
        batch_size = text_tokens.shape[0]
        text_length = text_tokens.shape[1]
        
        # Concatenate text and garment embeddings
        combined_length = text_length + self.num_tokens
        combined_embeddings = torch.cat([text_tokens, garment_embeddings], dim=1)
        
        # Add position encoding for the combined sequence
        if combined_length <= self.max_length:
            pos_encoding = self.pos_encoding[:, :combined_length, :].to(text_tokens.device)
            combined_embeddings = combined_embeddings + pos_encoding
        
        return combined_embeddings
    
    def compute_embedding_loss(
        self,
        garment_embeddings: torch.Tensor,
        target_embeddings: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute regularization loss for embeddings
        
        Args:
            garment_embeddings: Generated garment embeddings
            target_embeddings: Optional target embeddings for supervision
            
        Returns:
            Embedding loss tensor
        """
        # L2 regularization on learnable embeddings
        reg_loss = torch.mean(torch.norm(self.garment_embeddings, dim=1))
        
        # Diversity loss to encourage different tokens to be different
        similarity_matrix = torch.mm(
            F.normalize(self.garment_embeddings, dim=1),
            F.normalize(self.garment_embeddings, dim=1).t()
        )
        # Penalize high similarity between different tokens
        diversity_loss = torch.mean(
            torch.triu(similarity_matrix, diagonal=1) ** 2
        )
        
        total_loss = 0.01 * reg_loss + 0.1 * diversity_loss
        
        # If target embeddings provided, add supervision loss
        if target_embeddings is not None:
            supervision_loss = F.mse_loss(garment_embeddings, target_embeddings)
            total_loss = total_loss + supervision_loss
        
        return total_loss
    
    def interpolate_embeddings(
        self,
        garment_latent_1: torch.Tensor,
        garment_latent_2: torch.Tensor,
        alpha: float = 0.5
    ) -> torch.Tensor:
        """
        Interpolate between two garment embeddings
        
        Args:
            garment_latent_1: First garment latent
            garment_latent_2: Second garment latent
            alpha: Interpolation factor (0 to 1)
            
        Returns:
            Interpolated embeddings
        """
        embeddings_1 = self.forward(garment_latent_1)["garment_embeddings"]
        embeddings_2 = self.forward(garment_latent_2)["garment_embeddings"]
        
        interpolated = alpha * embeddings_1 + (1 - alpha) * embeddings_2
        
        return interpolated
