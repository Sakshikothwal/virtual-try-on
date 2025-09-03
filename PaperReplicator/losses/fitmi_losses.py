"""
Loss functions for FITMI model as described in the paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import torchvision.models as models
from torchvision import transforms

class FITMILoss(nn.Module):
    """
    Combined loss function for FITMI model
    
    Implements all loss components mentioned in the paper:
    - L1 reconstruction loss
    - VGG perceptual loss
    - Style loss
    - Hole loss
    - Total variation loss
    """
    
    def __init__(
        self,
        lambda_l1: float = 1.0,
        lambda_vgg: float = 10.0,
        lambda_style: float = 120.0,
        lambda_hole: float = 6.0,
        lambda_tv: float = 0.1,
        device: str = "cuda"
    ):
        super().__init__()
        
        self.lambda_l1 = lambda_l1
        self.lambda_vgg = lambda_vgg
        self.lambda_style = lambda_style
        self.lambda_hole = lambda_hole
        self.lambda_tv = lambda_tv
        self.device = device
        
        # Individual loss components
        self.l1_loss = nn.L1Loss()
        self.perceptual_loss = PerceptualLoss(device=device)
        self.style_loss = StyleLoss(device=device)
        self.hole_loss = HoleLoss()
        self.tv_loss = TVLoss()
        
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined FITMI loss
        
        Args:
            outputs: Model outputs containing 'generated_image', 'mask', etc.
            targets: Target values containing 'target_image', 'mask', etc.
            
        Returns:
            Dictionary of individual and total losses
        """
        generated_image = outputs["generated_image"]
        target_image = targets["target_image"]
        mask = targets.get("mask", None)
        
        losses = {}
        
        # L1 reconstruction loss
        l1_loss = self.l1_loss(generated_image, target_image)
        losses["l1_loss"] = l1_loss
        
        # VGG perceptual loss
        vgg_loss = self.perceptual_loss(generated_image, target_image)
        losses["vgg_loss"] = vgg_loss
        
        # Style loss
        style_loss = self.style_loss(generated_image, target_image)
        losses["style_loss"] = style_loss
        
        # Hole loss (if mask is provided)
        if mask is not None:
            hole_loss = self.hole_loss(generated_image, target_image, mask)
            losses["hole_loss"] = hole_loss
        else:
            losses["hole_loss"] = torch.tensor(0.0, device=generated_image.device)
        
        # Total variation loss
        tv_loss = self.tv_loss(generated_image)
        losses["tv_loss"] = tv_loss
        
        # Combine all losses
        total_loss = (
            self.lambda_l1 * losses["l1_loss"] +
            self.lambda_vgg * losses["vgg_loss"] +
            self.lambda_style * losses["style_loss"] +
            self.lambda_hole * losses["hole_loss"] +
            self.lambda_tv * losses["tv_loss"]
        )
        
        losses["total_loss"] = total_loss
        
        return losses

class PerceptualLoss(nn.Module):
    """
    VGG-based perceptual loss
    Compares high-level features from pre-trained VGG network
    """
    
    def __init__(
        self,
        layers: list = ["relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1"],
        device: str = "cuda"
    ):
        super().__init__()
        
        self.layers = layers
        self.device = device
        
        # Load pre-trained VGG19
        vgg = models.vgg19(pretrained=True).features
        vgg.eval()
        for param in vgg.parameters():
            param.requires_grad = False
        
        self.vgg = vgg.to(device)
        
        # Normalization for ImageNet pre-trained models
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        # Layer mapping
        self.layer_mapping = {
            "relu1_1": 1, "relu1_2": 3,
            "relu2_1": 6, "relu2_2": 8,
            "relu3_1": 11, "relu3_2": 13, "relu3_3": 15, "relu3_4": 17,
            "relu4_1": 20, "relu4_2": 22, "relu4_3": 24, "relu4_4": 26,
            "relu5_1": 29, "relu5_2": 31, "relu5_3": 33, "relu5_4": 35
        }
    
    def extract_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract VGG features at specified layers"""
        features = {}
        
        # Normalize input
        x_norm = self.normalize(x)
        
        h = x_norm
        for i, layer in enumerate(self.vgg):
            h = layer(h)
            
            # Check if this is a target layer
            for layer_name, layer_idx in self.layer_mapping.items():
                if i == layer_idx and layer_name in self.layers:
                    features[layer_name] = h
        
        return features
    
    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute perceptual loss"""
        # Extract features
        gen_features = self.extract_features(generated)
        target_features = self.extract_features(target)
        
        # Compute loss for each layer
        loss = 0.0
        for layer in self.layers:
            if layer in gen_features and layer in target_features:
                layer_loss = F.mse_loss(gen_features[layer], target_features[layer])
                loss += layer_loss
        
        return loss / len(self.layers)

class StyleLoss(nn.Module):
    """
    Gram matrix-based style loss
    Measures texture and style differences
    """
    
    def __init__(
        self,
        layers: list = ["relu2_1", "relu3_1", "relu4_1", "relu5_1"],
        device: str = "cuda"
    ):
        super().__init__()
        
        self.perceptual_loss = PerceptualLoss(layers=layers, device=device)
    
    def gram_matrix(self, features: torch.Tensor) -> torch.Tensor:
        """Compute Gram matrix for style representation"""
        batch_size, channels, height, width = features.shape
        features_flat = features.view(batch_size, channels, height * width)
        gram = torch.bmm(features_flat, features_flat.transpose(1, 2))
        return gram / (channels * height * width)
    
    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute style loss"""
        # Extract features
        gen_features = self.perceptual_loss.extract_features(generated)
        target_features = self.perceptual_loss.extract_features(target)
        
        # Compute Gram matrix loss
        loss = 0.0
        for layer in self.perceptual_loss.layers:
            if layer in gen_features and layer in target_features:
                gen_gram = self.gram_matrix(gen_features[layer])
                target_gram = self.gram_matrix(target_features[layer])
                layer_loss = F.mse_loss(gen_gram, target_gram)
                loss += layer_loss
        
        return loss / len(self.perceptual_loss.layers)

class HoleLoss(nn.Module):
    """
    Hole loss for masked regions
    Focuses reconstruction loss on important regions
    """
    
    def __init__(self, loss_type: str = "l1"):
        super().__init__()
        
        if loss_type == "l1":
            self.loss_fn = nn.L1Loss(reduction='none')
        elif loss_type == "l2":
            self.loss_fn = nn.MSELoss(reduction='none')
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
    
    def forward(
        self,
        generated: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute hole loss
        
        Args:
            generated: Generated image
            target: Target image
            mask: Binary mask (1 for hole regions, 0 for valid regions)
        """
        # Compute pixelwise loss
        pixelwise_loss = self.loss_fn(generated, target)
        
        # Apply mask (focus on masked regions)
        masked_loss = pixelwise_loss * mask
        
        # Compute mean loss for masked regions
        if mask.sum() > 0:
            hole_loss = masked_loss.sum() / mask.sum()
        else:
            hole_loss = torch.tensor(0.0, device=generated.device)
        
        return hole_loss

class TVLoss(nn.Module):
    """
    Total Variation Loss
    Encourages spatial smoothness to reduce noise
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute total variation loss"""
        batch_size, channels, height, width = x.shape
        
        # Compute differences
        tv_h = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        tv_w = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        
        # Compute mean
        tv_loss = (tv_h.sum() + tv_w.sum()) / (batch_size * channels * height * width)
        
        return tv_loss

class AdvLoss(nn.Module):
    """
    Adversarial loss for GAN training (if needed)
    """
    
    def __init__(self, loss_type: str = "lsgan"):
        super().__init__()
        
        self.loss_type = loss_type
        
        if loss_type == "lsgan":
            self.criterion = nn.MSELoss()
        elif loss_type == "vanilla":
            self.criterion = nn.BCEWithLogitsLoss()
        elif loss_type == "wgan":
            self.criterion = None
        else:
            raise ValueError(f"Unsupported adversarial loss: {loss_type}")
    
    def forward(
        self,
        discriminator_output: torch.Tensor,
        is_real: bool
    ) -> torch.Tensor:
        """Compute adversarial loss"""
        if self.loss_type == "wgan":
            if is_real:
                return -discriminator_output.mean()
            else:
                return discriminator_output.mean()
        else:
            if is_real:
                target = torch.ones_like(discriminator_output)
            else:
                target = torch.zeros_like(discriminator_output)
            
            return self.criterion(discriminator_output, target)

class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance
    Useful for mask prediction tasks
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0):
        super().__init__()
        
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss"""
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )
        
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        return focal_loss.mean()
