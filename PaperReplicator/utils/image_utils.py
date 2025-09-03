"""
Image utility functions for FITMI Virtual Try-On System
"""

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import os
from typing import Union, Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)

def save_image(
    tensor: torch.Tensor,
    filepath: str,
    nrow: int = 8,
    padding: int = 2,
    normalize: bool = True,
    range: Optional[Tuple[float, float]] = None,
    scale_each: bool = False,
    pad_value: float = 0
):
    """
    Save tensor as image file
    
    Args:
        tensor: Image tensor to save
        filepath: Output file path
        nrow: Number of images per row in grid
        padding: Padding between images
        normalize: Whether to normalize tensor
        range: Value range for normalization
        scale_each: Whether to scale each image individually
        pad_value: Padding value
    """
    from torchvision.utils import save_image as tv_save_image
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Handle single image
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    
    # Clamp values
    if normalize:
        if range is None:
            range = (0, 1)
        tensor = torch.clamp(tensor, range[0], range[1])
    
    tv_save_image(
        tensor, filepath, nrow=nrow, padding=padding,
        normalize=normalize, range=range, scale_each=scale_each, pad_value=pad_value
    )

def load_image(
    filepath: str,
    size: Optional[Tuple[int, int]] = None,
    mode: str = "RGB"
) -> Image.Image:
    """
    Load image from file
    
    Args:
        filepath: Path to image file
        size: Target size (width, height)
        mode: Image mode (RGB, RGBA, L, etc.)
        
    Returns:
        PIL Image
    """
    try:
        image = Image.open(filepath).convert(mode)
        
        if size is not None:
            image = image.resize(size, Image.LANCZOS)
        
        return image
    except Exception as e:
        logger.error(f"Error loading image {filepath}: {e}")
        # Return placeholder image
        if size is None:
            size = (512, 512)
        return Image.new(mode, size, (128, 128, 128))

def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Convert tensor to PIL Image
    
    Args:
        tensor: Image tensor [3, H, W] or [1, 3, H, W]
        
    Returns:
        PIL Image
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    # Denormalize if needed
    if tensor.min() < 0:
        tensor = (tensor + 1) / 2  # Assuming [-1, 1] range
    
    tensor = torch.clamp(tensor, 0, 1)
    
    # Convert to numpy
    np_image = tensor.cpu().numpy().transpose(1, 2, 0)
    np_image = (np_image * 255).astype(np.uint8)
    
    return Image.fromarray(np_image)

def pil_to_tensor(
    image: Image.Image,
    normalize: bool = True
) -> torch.Tensor:
    """
    Convert PIL Image to tensor
    
    Args:
        image: PIL Image
        normalize: Whether to normalize to [0, 1]
        
    Returns:
        Image tensor [3, H, W]
    """
    transform = transforms.ToTensor()
    tensor = transform(image)
    
    if not normalize:
        tensor = tensor * 255
    
    return tensor

def create_image_grid(
    images: List[torch.Tensor],
    nrow: int = 4,
    padding: int = 2,
    pad_value: float = 0
) -> torch.Tensor:
    """
    Create grid of images
    
    Args:
        images: List of image tensors
        nrow: Number of images per row
        padding: Padding between images
        pad_value: Padding value
        
    Returns:
        Grid tensor
    """
    from torchvision.utils import make_grid
    
    # Stack images
    image_tensor = torch.stack(images)
    
    # Create grid
    grid = make_grid(image_tensor, nrow=nrow, padding=padding, pad_value=pad_value)
    
    return grid

def resize_tensor(
    tensor: torch.Tensor,
    size: Tuple[int, int],
    mode: str = "bilinear",
    align_corners: bool = False
) -> torch.Tensor:
    """
    Resize tensor using interpolation
    
    Args:
        tensor: Input tensor
        size: Target size (height, width)
        mode: Interpolation mode
        align_corners: Whether to align corners
        
    Returns:
        Resized tensor
    """
    return F.interpolate(
        tensor.unsqueeze(0) if tensor.dim() == 3 else tensor,
        size=size,
        mode=mode,
        align_corners=align_corners
    ).squeeze(0) if tensor.dim() == 3 else F.interpolate(tensor, size=size, mode=mode, align_corners=align_corners)

def apply_gaussian_blur(
    tensor: torch.Tensor,
    kernel_size: int = 5,
    sigma: float = 1.0
) -> torch.Tensor:
    """
    Apply Gaussian blur to tensor
    
    Args:
        tensor: Input tensor
        kernel_size: Blur kernel size
        sigma: Gaussian sigma
        
    Returns:
        Blurred tensor
    """
    from torchvision.transforms import GaussianBlur
    
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    
    blur_transform = GaussianBlur(kernel_size, sigma)
    blurred = blur_transform(tensor)
    
    if squeeze:
        blurred = blurred.squeeze(0)
    
    return blurred

def overlay_images(
    background: torch.Tensor,
    foreground: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 1.0
) -> torch.Tensor:
    """
    Overlay foreground image on background using mask
    
    Args:
        background: Background image tensor
        foreground: Foreground image tensor
        mask: Binary mask tensor
        alpha: Blending alpha
        
    Returns:
        Overlaid image tensor
    """
    # Ensure mask is in correct format
    if mask.dim() == 3 and mask.size(0) == 1:
        mask = mask.squeeze(0)
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    
    # Blend images
    result = background * (1 - alpha * mask) + foreground * alpha * mask
    
    return torch.clamp(result, 0, 1)

def create_checkerboard(
    size: Tuple[int, int],
    square_size: int = 32,
    color1: Tuple[int, int, int] = (200, 200, 200),
    color2: Tuple[int, int, int] = (255, 255, 255)
) -> Image.Image:
    """
    Create checkerboard pattern
    
    Args:
        size: Image size (width, height)
        square_size: Size of checkerboard squares
        color1: First color
        color2: Second color
        
    Returns:
        Checkerboard image
    """
    width, height = size
    image = Image.new("RGB", size, color1)
    draw = ImageDraw.Draw(image)
    
    for y in range(0, height, square_size):
        for x in range(0, width, square_size):
            if (x // square_size + y // square_size) % 2 == 0:
                draw.rectangle(
                    [x, y, x + square_size, y + square_size],
                    fill=color2
                )
    
    return image

def add_text_overlay(
    image: Image.Image,
    text: str,
    position: Tuple[int, int] = (10, 10),
    font_size: int = 20,
    color: Tuple[int, int, int] = (255, 255, 255),
    background_color: Optional[Tuple[int, int, int]] = (0, 0, 0)
) -> Image.Image:
    """
    Add text overlay to image
    
    Args:
        image: Input image
        text: Text to add
        position: Text position (x, y)
        font_size: Font size
        color: Text color
        background_color: Background color for text
        
    Returns:
        Image with text overlay
    """
    image_copy = image.copy()
    draw = ImageDraw.Draw(image_copy)
    
    # Try to load font
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        try:
            font = ImageFont.load_default()
        except:
            font = None
    
    # Get text bounding box
    if font:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
    else:
        text_width = len(text) * 8
        text_height = 12
    
    # Draw background rectangle
    if background_color:
        padding = 4
        draw.rectangle([
            position[0] - padding,
            position[1] - padding,
            position[0] + text_width + padding,
            position[1] + text_height + padding
        ], fill=background_color)
    
    # Draw text
    draw.text(position, text, fill=color, font=font)
    
    return image_copy

def compute_histogram(
    tensor: torch.Tensor,
    bins: int = 256
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute histogram of tensor values
    
    Args:
        tensor: Input tensor
        bins: Number of histogram bins
        
    Returns:
        Histogram counts and bin edges
    """
    np_array = tensor.cpu().numpy().flatten()
    counts, bin_edges = np.histogram(np_array, bins=bins, range=(0, 1))
    
    return counts, bin_edges

def adjust_brightness(
    tensor: torch.Tensor,
    factor: float
) -> torch.Tensor:
    """
    Adjust brightness of image tensor
    
    Args:
        tensor: Input tensor
        factor: Brightness factor (1.0 = no change)
        
    Returns:
        Brightness-adjusted tensor
    """
    return torch.clamp(tensor * factor, 0, 1)

def adjust_contrast(
    tensor: torch.Tensor,
    factor: float
) -> torch.Tensor:
    """
    Adjust contrast of image tensor
    
    Args:
        tensor: Input tensor
        factor: Contrast factor (1.0 = no change)
        
    Returns:
        Contrast-adjusted tensor
    """
    mean = tensor.mean()
    return torch.clamp((tensor - mean) * factor + mean, 0, 1)

def adjust_saturation(
    tensor: torch.Tensor,
    factor: float
) -> torch.Tensor:
    """
    Adjust saturation of image tensor
    
    Args:
        tensor: Input RGB tensor
        factor: Saturation factor (1.0 = no change)
        
    Returns:
        Saturation-adjusted tensor
    """
    # Convert to grayscale
    gray = 0.299 * tensor[0] + 0.587 * tensor[1] + 0.114 * tensor[2]
    gray = gray.unsqueeze(0).expand_as(tensor)
    
    # Blend with original
    return torch.clamp(gray + factor * (tensor - gray), 0, 1)

def create_visualization_grid(
    person_image: torch.Tensor,
    garment_image: torch.Tensor,
    generated_image: torch.Tensor,
    pose_map: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Create visualization grid showing inputs and outputs
    
    Args:
        person_image: Person image tensor
        garment_image: Garment image tensor  
        generated_image: Generated result tensor
        pose_map: Optional pose map tensor
        mask: Optional mask tensor
        
    Returns:
        Visualization grid tensor
    """
    images = [person_image, garment_image, generated_image]
    
    # Add pose map if available
    if pose_map is not None:
        # Convert pose map to RGB visualization
        pose_rgb = pose_map[:3] if pose_map.size(0) >= 3 else pose_map.expand(3, -1, -1)
        images.append(pose_rgb)
    
    # Add mask if available
    if mask is not None:
        mask_rgb = mask.expand(3, -1, -1)
        images.append(mask_rgb)
    
    # Create grid
    grid = create_image_grid(images, nrow=len(images))
    
    return grid

def enhance_image_quality(
    tensor: torch.Tensor,
    brightness: float = 1.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    sharpness: float = 1.0
) -> torch.Tensor:
    """
    Enhance image quality with multiple adjustments
    
    Args:
        tensor: Input tensor
        brightness: Brightness factor
        contrast: Contrast factor
        saturation: Saturation factor
        sharpness: Sharpness factor
        
    Returns:
        Enhanced tensor
    """
    enhanced = tensor.clone()
    
    # Apply brightness
    if brightness != 1.0:
        enhanced = adjust_brightness(enhanced, brightness)
    
    # Apply contrast
    if contrast != 1.0:
        enhanced = adjust_contrast(enhanced, contrast)
    
    # Apply saturation
    if saturation != 1.0:
        enhanced = adjust_saturation(enhanced, saturation)
    
    # Apply sharpening (simple unsharp mask)
    if sharpness != 1.0:
        blurred = apply_gaussian_blur(enhanced, kernel_size=3, sigma=0.5)
        enhanced = enhanced + (sharpness - 1.0) * (enhanced - blurred)
        enhanced = torch.clamp(enhanced, 0, 1)
    
    return enhanced

def batch_process_images(
    image_paths: List[str],
    process_fn,
    output_dir: str,
    batch_size: int = 8
):
    """
    Process images in batches
    
    Args:
        image_paths: List of image file paths
        process_fn: Processing function
        output_dir: Output directory
        batch_size: Batch size
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        
        # Load batch
        batch_images = []
        for path in batch_paths:
            try:
                image = load_image(path)
                batch_images.append(pil_to_tensor(image))
            except Exception as e:
                logger.error(f"Error loading {path}: {e}")
                continue
        
        if not batch_images:
            continue
        
        # Stack into batch tensor
        batch_tensor = torch.stack(batch_images)
        
        try:
            # Process batch
            processed_batch = process_fn(batch_tensor)
            
            # Save results
            for j, processed in enumerate(processed_batch):
                output_path = os.path.join(
                    output_dir,
                    f"processed_{os.path.basename(batch_paths[j])}"
                )
                save_image(processed, output_path)
                
        except Exception as e:
            logger.error(f"Error processing batch starting at {i}: {e}")
            continue
        
        logger.info(f"Processed batch {i // batch_size + 1}/{(len(image_paths) - 1) // batch_size + 1}")
