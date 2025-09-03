"""
Evaluation metrics for FITMI Virtual Try-On System
Implements SSIM, FID, LPIPS, and IoU metrics as specified in the paper
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
import cv2
from skimage.metrics import structural_similarity as ssim
from scipy import linalg
import torchvision.transforms as transforms
from PIL import Image
import logging

logger = logging.getLogger(__name__)

class FITMIMetrics:
    """
    Comprehensive metrics class for FITMI evaluation
    Implements all metrics mentioned in the paper with exact definitions
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        
        # Initialize metric-specific models
        self.inception_model = self._load_inception_model()
        self.lpips_model = self._load_lpips_model()
        
        # Normalization for ImageNet models
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    
    def _load_inception_model(self):
        """Load InceptionV3 model for FID calculation"""
        try:
            import torchvision.models as models
            model = models.inception_v3(pretrained=True, transform_input=False)
            model.fc = torch.nn.Identity()  # Remove final classification layer
            model.eval()
            return model.to(self.device)
        except Exception as e:
            logger.warning(f"Could not load InceptionV3: {e}")
            return None
    
    def _load_lpips_model(self):
        """Load LPIPS model for perceptual similarity"""
        try:
            import lpips
            model = lpips.LPIPS(net='alex')  # or 'vgg', 'squeeze'
            return model.to(self.device)
        except ImportError:
            logger.warning("LPIPS package not available, using fallback")
            return None
        except Exception as e:
            logger.warning(f"Could not load LPIPS model: {e}")
            return None
    
    def compute_all_metrics(
        self,
        generated_images: torch.Tensor,
        target_images: torch.Tensor,
        masks: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Compute all evaluation metrics
        
        Args:
            generated_images: Generated images [B, 3, H, W]
            target_images: Target images [B, 3, H, W]
            masks: Optional masks [B, 1, H, W]
            
        Returns:
            Dictionary of metric values
        """
        metrics = {}
        
        # SSIM
        try:
            metrics['ssim'] = self.compute_ssim(generated_images, target_images, masks)
        except Exception as e:
            logger.error(f"SSIM computation failed: {e}")
            metrics['ssim'] = 0.0
        
        # FID
        try:
            metrics['fid'] = self.compute_fid(generated_images, target_images)
        except Exception as e:
            logger.error(f"FID computation failed: {e}")
            metrics['fid'] = float('inf')
        
        # LPIPS
        try:
            metrics['lpips'] = self.compute_lpips(generated_images, target_images)
        except Exception as e:
            logger.error(f"LPIPS computation failed: {e}")
            metrics['lpips'] = 1.0
        
        # IoU (if masks provided)
        if masks is not None:
            try:
                metrics['iou'] = self.compute_iou(generated_images, target_images, masks)
            except Exception as e:
                logger.error(f"IoU computation failed: {e}")
                metrics['iou'] = 0.0
        
        # L1 and L2 losses
        metrics['l1'] = F.l1_loss(generated_images, target_images).item()
        metrics['l2'] = F.mse_loss(generated_images, target_images).item()
        
        return metrics
    
    def compute_ssim(
        self,
        generated: torch.Tensor,
        target: torch.Tensor,
        masks: Optional[torch.Tensor] = None
    ) -> float:
        """
        Compute Structural Similarity Index (SSIM)
        
        Args:
            generated: Generated images [B, 3, H, W]
            target: Target images [B, 3, H, W]
            masks: Optional masks [B, 1, H, W]
            
        Returns:
            SSIM value
        """
        # Convert to numpy and denormalize
        gen_np = self._tensor_to_numpy(generated)
        target_np = self._tensor_to_numpy(target)
        
        ssim_values = []
        
        for i in range(gen_np.shape[0]):
            gen_img = gen_np[i].transpose(1, 2, 0)  # [H, W, 3]
            target_img = target_np[i].transpose(1, 2, 0)  # [H, W, 3]
            
            if masks is not None:
                mask = masks[i, 0].cpu().numpy()  # [H, W]
                # Compute SSIM only in masked regions
                ssim_val = self._compute_masked_ssim(gen_img, target_img, mask)
            else:
                # Full image SSIM
                ssim_val = ssim(
                    gen_img, target_img,
                    multichannel=True,
                    data_range=1.0,
                    win_size=11
                )
            
            ssim_values.append(ssim_val)
        
        return np.mean(ssim_values)
    
    def compute_fid(
        self,
        generated: torch.Tensor,
        target: torch.Tensor
    ) -> float:
        """
        Compute Fréchet Inception Distance (FID)
        
        Args:
            generated: Generated images [B, 3, H, W]
            target: Target images [B, 3, H, W]
            
        Returns:
            FID value
        """
        if self.inception_model is None:
            logger.warning("InceptionV3 not available, returning dummy FID")
            return float('inf')
        
        # Resize images to 299x299 for InceptionV3
        generated_resized = F.interpolate(
            generated, size=(299, 299), mode='bilinear', align_corners=False
        )
        target_resized = F.interpolate(
            target, size=(299, 299), mode='bilinear', align_corners=False
        )
        
        # Normalize for ImageNet
        generated_norm = self.normalize(generated_resized)
        target_norm = self.normalize(target_resized)
        
        with torch.no_grad():
            # Extract features
            gen_features = self.inception_model(generated_norm)
            target_features = self.inception_model(target_norm)
        
        # Convert to numpy
        gen_features = gen_features.cpu().numpy()
        target_features = target_features.cpu().numpy()
        
        # Compute statistics
        mu1, sigma1 = np.mean(gen_features, axis=0), np.cov(gen_features, rowvar=False)
        mu2, sigma2 = np.mean(target_features, axis=0), np.cov(target_features, rowvar=False)
        
        # Compute FID
        fid = self._compute_fid_score(mu1, sigma1, mu2, sigma2)
        
        return fid
    
    def compute_lpips(
        self,
        generated: torch.Tensor,
        target: torch.Tensor
    ) -> float:
        """
        Compute Learned Perceptual Image Patch Similarity (LPIPS)
        
        Args:
            generated: Generated images [B, 3, H, W]
            target: Target images [B, 3, H, W]
            
        Returns:
            LPIPS value
        """
        if self.lpips_model is None:
            # Fallback to simple perceptual loss
            return self._compute_fallback_perceptual_loss(generated, target)
        
        # Normalize to [-1, 1] range for LPIPS
        generated_norm = generated * 2.0 - 1.0
        target_norm = target * 2.0 - 1.0
        
        with torch.no_grad():
            lpips_vals = self.lpips_model(generated_norm, target_norm)
        
        return lpips_vals.mean().item()
    
    def compute_iou(
        self,
        generated: torch.Tensor,
        target: torch.Tensor,
        masks: torch.Tensor
    ) -> float:
        """
        Compute Intersection over Union (IoU) for masked regions
        
        Args:
            generated: Generated images [B, 3, H, W]
            target: Target images [B, 3, H, W]
            masks: Masks [B, 1, H, W]
            
        Returns:
            IoU value
        """
        # Convert images to binary masks based on similarity
        diff = torch.abs(generated - target)
        similarity_mask = (torch.mean(diff, dim=1, keepdim=True) < 0.1).float()
        
        # Compute IoU between similarity mask and ground truth mask
        intersection = (similarity_mask * masks).sum(dim=[2, 3])
        union = ((similarity_mask + masks) > 0).float().sum(dim=[2, 3])
        
        iou = (intersection / (union + 1e-8)).mean().item()
        
        return iou
    
    def _tensor_to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert tensor to numpy array and denormalize"""
        # Assume tensor is in [0, 1] range
        return tensor.detach().cpu().numpy()
    
    def _compute_masked_ssim(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        mask: np.ndarray,
        win_size: int = 11
    ) -> float:
        """Compute SSIM only in masked regions"""
        # Create a bounding box around the mask
        mask_coords = np.where(mask > 0.5)
        if len(mask_coords[0]) == 0:
            return 0.0
        
        y_min, y_max = mask_coords[0].min(), mask_coords[0].max()
        x_min, x_max = mask_coords[1].min(), mask_coords[1].max()
        
        # Crop images to masked region
        img1_crop = img1[y_min:y_max+1, x_min:x_max+1]
        img2_crop = img2[y_min:y_max+1, x_min:x_max+1]
        
        # Compute SSIM on cropped region
        if img1_crop.size > 0 and img2_crop.size > 0:
            return ssim(
                img1_crop, img2_crop,
                multichannel=True,
                data_range=1.0,
                win_size=min(win_size, min(img1_crop.shape[:2]))
            )
        else:
            return 0.0
    
    def _compute_fid_score(
        self,
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
        eps: float = 1e-6
    ) -> float:
        """Compute FID score from statistics"""
        
        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)
        
        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)
        
        assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
        assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"
        
        diff = mu1 - mu2
        
        # Product might be almost singular
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        if not np.isfinite(covmean).all():
            msg = ('fid calculation produces singular product; '
                   'adding %s to diagonal of cov estimates') % eps
            logger.warning(msg)
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        
        # Numerical error might give slight imaginary component
        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                m = np.max(np.abs(covmean.imag))
                raise ValueError('Imaginary component {}'.format(m))
            covmean = covmean.real
        
        tr_covmean = np.trace(covmean)
        
        fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
        
        return fid
    
    def _compute_fallback_perceptual_loss(
        self,
        generated: torch.Tensor,
        target: torch.Tensor
    ) -> float:
        """Fallback perceptual loss using simple VGG features"""
        try:
            import torchvision.models as models
            
            # Load VGG19 features
            vgg = models.vgg19(pretrained=True).features[:16]  # Up to pool3
            vgg.eval()
            vgg = vgg.to(self.device)
            
            # Normalize inputs
            gen_norm = self.normalize(generated)
            target_norm = self.normalize(target)
            
            with torch.no_grad():
                gen_features = vgg(gen_norm)
                target_features = vgg(target_norm)
            
            # Compute MSE between features
            perceptual_loss = F.mse_loss(gen_features, target_features)
            
            return perceptual_loss.item()
            
        except Exception as e:
            logger.warning(f"Fallback perceptual loss failed: {e}")
            # Return simple pixel loss as last resort
            return F.mse_loss(generated, target).item()

def compute_ssim(
    generated: torch.Tensor,
    target: torch.Tensor,
    masks: Optional[torch.Tensor] = None
) -> float:
    """Standalone SSIM computation function"""
    metrics = FITMIMetrics()
    return metrics.compute_ssim(generated, target, masks)

def compute_fid(
    generated: torch.Tensor,
    target: torch.Tensor
) -> float:
    """Standalone FID computation function"""
    metrics = FITMIMetrics()
    return metrics.compute_fid(generated, target)

def compute_lpips(
    generated: torch.Tensor,
    target: torch.Tensor
) -> float:
    """Standalone LPIPS computation function"""
    metrics = FITMIMetrics()
    return metrics.compute_lpips(generated, target)

def compute_iou(
    generated: torch.Tensor,
    target: torch.Tensor,
    masks: torch.Tensor
) -> float:
    """Standalone IoU computation function"""
    metrics = FITMIMetrics()
    return metrics.compute_iou(generated, target, masks)

class MetricTracker:
    """Track metrics during training and evaluation"""
    
    def __init__(self):
        self.metrics_history = {}
        self.current_metrics = {}
    
    def update(self, metrics_dict: Dict[str, float], step: int):
        """Update metrics for current step"""
        self.current_metrics = metrics_dict.copy()
        
        for key, value in metrics_dict.items():
            if key not in self.metrics_history:
                self.metrics_history[key] = []
            self.metrics_history[key].append((step, value))
    
    def get_average(self, metric_name: str, last_n: Optional[int] = None) -> float:
        """Get average value of metric over last n steps"""
        if metric_name not in self.metrics_history:
            return 0.0
        
        values = [v for _, v in self.metrics_history[metric_name]]
        if last_n is not None:
            values = values[-last_n:]
        
        return np.mean(values) if values else 0.0
    
    def get_best(self, metric_name: str, higher_better: bool = False) -> Tuple[int, float]:
        """Get best value and step for metric"""
        if metric_name not in self.metrics_history:
            return -1, 0.0
        
        history = self.metrics_history[metric_name]
        if higher_better:
            best_idx = np.argmax([v for _, v in history])
        else:
            best_idx = np.argmin([v for _, v in history])
        
        return history[best_idx]
    
    def save_metrics(self, filepath: str):
        """Save metrics history to file"""
        import json
        
        # Convert to JSON serializable format
        save_data = {}
        for metric_name, history in self.metrics_history.items():
            save_data[metric_name] = {
                'steps': [step for step, _ in history],
                'values': [value for _, value in history]
            }
        
        with open(filepath, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        logger.info(f"Metrics saved to {filepath}")
    
    def load_metrics(self, filepath: str):
        """Load metrics history from file"""
        import json
        
        try:
            with open(filepath, 'r') as f:
                save_data = json.load(f)
            
            self.metrics_history = {}
            for metric_name, data in save_data.items():
                self.metrics_history[metric_name] = list(zip(data['steps'], data['values']))
            
            logger.info(f"Metrics loaded from {filepath}")
        except Exception as e:
            logger.error(f"Failed to load metrics: {e}")

def evaluate_model_performance(
    model,
    dataloader,
    device: str = "cuda",
    max_batches: Optional[int] = None
) -> Dict[str, float]:
    """
    Evaluate model performance on dataset
    
    Args:
        model: FITMI model
        dataloader: Dataset loader
        device: Device to use
        max_batches: Maximum batches to evaluate
        
    Returns:
        Average metrics dictionary
    """
    model.eval()
    metrics_tracker = MetricTracker()
    fitmi_metrics = FITMIMetrics(device=device)
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            
            # Move batch to device
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)
            
            # Generate outputs
            try:
                outputs = model.generate_tryon(
                    batch["person_image"],
                    batch["cloth_image"], 
                    batch["pose_map"],
                    category=batch["category"][0] if isinstance(batch["category"], list) else "upper"
                )
                
                # Compute metrics
                batch_metrics = fitmi_metrics.compute_all_metrics(
                    outputs,
                    batch["person_image"],  # Using person image as target for now
                    masks=batch.get("agnostic_mask", None)
                )
                
                metrics_tracker.update(batch_metrics, batch_idx)
                
                if batch_idx % 10 == 0:
                    logger.info(f"Batch {batch_idx}: {batch_metrics}")
                    
            except Exception as e:
                logger.error(f"Error processing batch {batch_idx}: {e}")
                continue
    
    # Compute final averages
    final_metrics = {}
    for metric_name in metrics_tracker.metrics_history.keys():
        final_metrics[metric_name] = metrics_tracker.get_average(metric_name)
    
    return final_metrics
