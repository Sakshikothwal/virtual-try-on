"""
Preprocessing utilities for FITMI Virtual Try-On System
Custom preprocessing pipelines for Viton-HD and Dress-Code datasets as specified in the paper
"""

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import cv2
from typing import Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)

class FITMIPreprocessor:
    """
    Custom preprocessing class for FITMI model
    Implements dataset-specific preprocessing as described in the paper
    """
    
    def __init__(
        self,
        person_image_size: Tuple[int, int] = (512, 768),
        garment_image_size: Tuple[int, int] = (512, 512),
        normalize_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        normalize_std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    ):
        self.person_image_size = person_image_size
        self.garment_image_size = garment_image_size
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
        
        # Base transforms
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=normalize_mean, std=normalize_std)
        
        # VITON-HD specific transforms
        self.viton_person_transform = transforms.Compose([
            transforms.Resize(person_image_size, transforms.InterpolationMode.LANCZOS),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std)
        ])
        
        self.viton_garment_transform = transforms.Compose([
            transforms.Resize(garment_image_size, transforms.InterpolationMode.LANCZOS),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std)
        ])
        
        # Dress-Code specific transforms
        self.dresscode_person_transform = transforms.Compose([
            transforms.Resize(person_image_size, transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(person_image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std)
        ])
        
        self.dresscode_garment_transform = transforms.Compose([
            transforms.Resize(garment_image_size, transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(garment_image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std)
        ])

def preprocess_person_image(
    image: Union[Image.Image, np.ndarray],
    category: str,
    target_size: Optional[Tuple[int, int]] = None,
    dataset_type: str = "auto"
) -> torch.Tensor:
    """
    Preprocess person image according to paper specifications
    
    Args:
        image: Input person image
        category: Garment category ('upper', 'lower', 'dresses')
        target_size: Target image size (width, height)
        dataset_type: Dataset type ('viton', 'dresscode', 'auto')
    
    Returns:
        Preprocessed image tensor
    """
    if target_size is None:
        target_size = (512, 768)
    
    # Convert to PIL if numpy
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    # Ensure RGB
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Auto-detect dataset type based on category
    if dataset_type == "auto":
        if category == "upper":
            dataset_type = "viton"
        else:
            dataset_type = "dresscode"
    
    # Apply preprocessing based on dataset type
    preprocessor = FITMIPreprocessor(person_image_size=target_size)
    
    if dataset_type == "viton":
        # VITON-HD preprocessing for upper body
        processed = _preprocess_viton_person(image, target_size, preprocessor)
    elif dataset_type == "dresscode":
        # Dress-Code preprocessing for lower/dresses
        processed = _preprocess_dresscode_person(image, target_size, category, preprocessor)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    return processed

def preprocess_garment_image(
    image: Union[Image.Image, np.ndarray],
    category: str,
    target_size: Optional[Tuple[int, int]] = None,
    dataset_type: str = "auto"
) -> torch.Tensor:
    """
    Preprocess garment image according to paper specifications
    
    Args:
        image: Input garment image
        category: Garment category ('upper', 'lower', 'dresses')
        target_size: Target image size (width, height)
        dataset_type: Dataset type ('viton', 'dresscode', 'auto')
    
    Returns:
        Preprocessed garment tensor
    """
    if target_size is None:
        target_size = (512, 512)
    
    # Convert to PIL if numpy
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    # Ensure RGB
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Auto-detect dataset type based on category
    if dataset_type == "auto":
        if category == "upper":
            dataset_type = "viton"
        else:
            dataset_type = "dresscode"
    
    # Apply preprocessing based on dataset type
    preprocessor = FITMIPreprocessor(garment_image_size=target_size)
    
    if dataset_type == "viton":
        # VITON-HD garment preprocessing
        processed = _preprocess_viton_garment(image, target_size, preprocessor)
    elif dataset_type == "dresscode":
        # Dress-Code garment preprocessing
        processed = _preprocess_dresscode_garment(image, target_size, category, preprocessor)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    return processed

def _preprocess_viton_person(
    image: Image.Image,
    target_size: Tuple[int, int],
    preprocessor: FITMIPreprocessor
) -> torch.Tensor:
    """VITON-HD specific person image preprocessing"""
    
    # Resize maintaining aspect ratio
    image = _resize_with_padding(image, target_size)
    
    # Apply color corrections specific to VITON-HD
    image = _apply_viton_color_correction(image)
    
    # Apply transforms
    tensor = preprocessor.viton_person_transform(image)
    
    return tensor

def _preprocess_viton_garment(
    image: Image.Image,
    target_size: Tuple[int, int],
    preprocessor: FITMIPreprocessor
) -> torch.Tensor:
    """VITON-HD specific garment image preprocessing"""
    
    # Remove background and center garment
    image = _remove_garment_background(image)
    
    # Resize maintaining aspect ratio
    image = _resize_with_padding(image, target_size, fill_color=(255, 255, 255))
    
    # Enhance garment details
    image = _enhance_garment_details(image)
    
    # Apply transforms
    tensor = preprocessor.viton_garment_transform(image)
    
    return tensor

def _preprocess_dresscode_person(
    image: Image.Image,
    target_size: Tuple[int, int],
    category: str,
    preprocessor: FITMIPreprocessor
) -> torch.Tensor:
    """Dress-Code specific person image preprocessing"""
    
    # Category-specific cropping
    if category == "lower":
        # Focus on lower body region
        image = _crop_lower_body(image)
    elif category == "dresses":
        # Full body with emphasis on dress region
        image = _crop_full_body(image)
    
    # Resize with center crop
    image = image.resize(target_size, Image.LANCZOS)
    
    # Apply Dress-Code specific color correction
    image = _apply_dresscode_color_correction(image, category)
    
    # Apply transforms
    tensor = preprocessor.dresscode_person_transform(image)
    
    return tensor

def _preprocess_dresscode_garment(
    image: Image.Image,
    target_size: Tuple[int, int],
    category: str,
    preprocessor: FITMIPreprocessor
) -> torch.Tensor:
    """Dress-Code specific garment image preprocessing"""
    
    # Remove background
    image = _remove_garment_background(image)
    
    # Category-specific processing
    if category == "lower":
        # Enhance lower garment features
        image = _enhance_lower_garment(image)
    elif category == "dresses":
        # Enhance dress features
        image = _enhance_dress_features(image)
    
    # Resize with padding
    image = _resize_with_padding(image, target_size, fill_color=(255, 255, 255))
    
    # Apply transforms
    tensor = preprocessor.dresscode_garment_transform(image)
    
    return tensor

def _resize_with_padding(
    image: Image.Image,
    target_size: Tuple[int, int],
    fill_color: Tuple[int, int, int] = (0, 0, 0)
) -> Image.Image:
    """Resize image with padding to maintain aspect ratio"""
    
    # Calculate scaling factor
    width_ratio = target_size[0] / image.width
    height_ratio = target_size[1] / image.height
    scale_factor = min(width_ratio, height_ratio)
    
    # Calculate new size
    new_width = int(image.width * scale_factor)
    new_height = int(image.height * scale_factor)
    
    # Resize image
    resized = image.resize((new_width, new_height), Image.LANCZOS)
    
    # Create new image with target size and fill color
    new_image = Image.new('RGB', target_size, fill_color)
    
    # Paste resized image in center
    x_offset = (target_size[0] - new_width) // 2
    y_offset = (target_size[1] - new_height) // 2
    new_image.paste(resized, (x_offset, y_offset))
    
    return new_image

def _remove_garment_background(image: Image.Image) -> Image.Image:
    """Remove background from garment image using simple thresholding"""
    
    # Convert to numpy for processing
    img_array = np.array(image)
    
    # Create mask for non-white pixels
    # Assuming white/light background
    threshold = 240
    mask = np.all(img_array > threshold, axis=2)
    
    # Create RGBA image
    rgba_array = np.zeros((img_array.shape[0], img_array.shape[1], 4), dtype=np.uint8)
    rgba_array[:, :, :3] = img_array
    rgba_array[:, :, 3] = (~mask * 255).astype(np.uint8)
    
    # Convert back to PIL and then to RGB with white background
    rgba_image = Image.fromarray(rgba_array, 'RGBA')
    rgb_image = Image.new('RGB', rgba_image.size, (255, 255, 255))
    rgb_image.paste(rgba_image, mask=rgba_image.split()[3])
    
    return rgb_image

def _apply_viton_color_correction(image: Image.Image) -> Image.Image:
    """Apply VITON-HD specific color correction"""
    
    # Enhance contrast slightly
    from PIL import ImageEnhance
    
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1.1)
    
    # Adjust brightness
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(1.05)
    
    # Slight color saturation
    enhancer = ImageEnhance.Color(image)
    image = enhancer.enhance(1.1)
    
    return image

def _apply_dresscode_color_correction(image: Image.Image, category: str) -> Image.Image:
    """Apply Dress-Code specific color correction"""
    
    from PIL import ImageEnhance
    
    # Category-specific adjustments
    if category == "lower":
        # Slightly higher contrast for lower garments
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.15)
    elif category == "dresses":
        # Balanced enhancement for dresses
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.08)
        
        enhancer = ImageEnhance.Color(image)
        image = enhancer.enhance(1.12)
    
    return image

def _enhance_garment_details(image: Image.Image) -> Image.Image:
    """Enhance garment texture and details"""
    
    # Apply unsharp mask for detail enhancement
    from PIL import ImageFilter
    
    # Create unsharp mask
    blurred = image.filter(ImageFilter.GaussianBlur(radius=1))
    
    # Blend original with unsharp mask
    enhanced = Image.blend(image, blurred, -0.5)  # Negative blend for sharpening
    
    return enhanced

def _enhance_lower_garment(image: Image.Image) -> Image.Image:
    """Enhance lower garment specific features"""
    
    # Focus on texture and wrinkle details
    from PIL import ImageEnhance, ImageFilter
    
    # Enhance sharpness for fabric texture
    enhancer = ImageEnhance.Sharpness(image)
    image = enhancer.enhance(1.2)
    
    # Slight edge enhancement
    image = image.filter(ImageFilter.EDGE_ENHANCE_MORE)
    
    return image

def _enhance_dress_features(image: Image.Image) -> Image.Image:
    """Enhance dress specific features"""
    
    from PIL import ImageEnhance
    
    # Enhance overall appearance
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1.1)
    
    enhancer = ImageEnhance.Color(image)
    image = enhancer.enhance(1.15)
    
    return image

def _crop_lower_body(image: Image.Image) -> Image.Image:
    """Crop image to focus on lower body region"""
    
    width, height = image.size
    
    # Crop lower 2/3 of the image
    top = height // 3
    cropped = image.crop((0, top, width, height))
    
    return cropped

def _crop_full_body(image: Image.Image) -> Image.Image:
    """Crop image for full body with dress emphasis"""
    
    width, height = image.size
    
    # Slight crop from top to focus on dress region
    top_crop = height // 8
    cropped = image.crop((0, top_crop, width, height))
    
    return cropped

def create_agnostic_representation(
    person_image: torch.Tensor,
    pose_map: torch.Tensor,
    category: str
) -> torch.Tensor:
    """
    Create agnostic person representation by removing clothing regions
    
    Args:
        person_image: Person image tensor [3, H, W]
        pose_map: Pose map tensor [18, H, W]
        category: Garment category
        
    Returns:
        Agnostic representation tensor
    """
    
    # Create mask based on category and pose
    if category == "upper":
        # Mask upper body region
        mask = _create_upper_body_mask(pose_map)
    elif category == "lower":
        # Mask lower body region  
        mask = _create_lower_body_mask(pose_map)
    elif category == "dresses":
        # Mask dress region
        mask = _create_dress_mask(pose_map)
    else:
        raise ValueError(f"Unknown category: {category}")
    
    # Apply mask to create agnostic representation
    agnostic = person_image.clone()
    agnostic = agnostic * (1 - mask) + mask * 0.5  # Fill masked regions with gray
    
    return agnostic

def _create_upper_body_mask(pose_map: torch.Tensor) -> torch.Tensor:
    """Create mask for upper body region based on pose keypoints"""
    
    # Extract relevant keypoints for upper body
    # Shoulders, elbows, wrists, chest
    keypoint_indices = [2, 3, 4, 5, 6, 7]  # OpenPose keypoint indices
    
    mask = torch.zeros(1, pose_map.shape[1], pose_map.shape[2])
    
    # Create rough upper body mask based on keypoints
    for idx in keypoint_indices:
        if idx < pose_map.shape[0]:
            keypoint_mask = pose_map[idx] > 0.1
            mask += keypoint_mask.unsqueeze(0).float()
    
    # Dilate mask to cover clothing region
    mask = torch.clamp(mask, 0, 1)
    
    # Simple dilation using max pooling
    mask = F.max_pool2d(mask.unsqueeze(0), kernel_size=21, stride=1, padding=10).squeeze(0)
    
    return mask

def _create_lower_body_mask(pose_map: torch.Tensor) -> torch.Tensor:
    """Create mask for lower body region based on pose keypoints"""
    
    # Lower body keypoints: hips, knees, ankles
    keypoint_indices = [8, 9, 10, 11, 12, 13]
    
    mask = torch.zeros(1, pose_map.shape[1], pose_map.shape[2])
    
    for idx in keypoint_indices:
        if idx < pose_map.shape[0]:
            keypoint_mask = pose_map[idx] > 0.1
            mask += keypoint_mask.unsqueeze(0).float()
    
    mask = torch.clamp(mask, 0, 1)
    
    # Dilate mask
    mask = F.max_pool2d(mask.unsqueeze(0), kernel_size=31, stride=1, padding=15).squeeze(0)
    
    return mask

def _create_dress_mask(pose_map: torch.Tensor) -> torch.Tensor:
    """Create mask for dress region based on pose keypoints"""
    
    # Combine upper and lower body for dress
    upper_mask = _create_upper_body_mask(pose_map)
    lower_mask = _create_lower_body_mask(pose_map)
    
    # Union of upper and lower masks
    dress_mask = torch.clamp(upper_mask + lower_mask, 0, 1)
    
    return dress_mask

def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
) -> torch.Tensor:
    """
    Denormalize tensor for visualization
    
    Args:
        tensor: Normalized tensor
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Denormalized tensor
    """
    
    denorm_tensor = tensor.clone()
    
    for i, (m, s) in enumerate(zip(mean, std)):
        denorm_tensor[i] = denorm_tensor[i] * s + m
    
    return torch.clamp(denorm_tensor, 0, 1)
