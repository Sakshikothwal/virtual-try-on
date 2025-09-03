"""
Dataset classes for FITMI Virtual Try-On System
Handles Viton-HD and Dress-Code datasets as specified in the paper
"""

import os
import json
import random
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import pandas as pd

from .preprocessing import preprocess_person_image, preprocess_garment_image
from .pose_estimation import extract_pose_maps

class FITMIDataset(Dataset):
    """
    Unified dataset class that automatically selects between Viton-HD and Dress-Code
    based on the category argument as described in the paper
    """
    
    def __init__(
        self,
        viton_hd_path: str,
        dress_code_path: str,
        category: str = "upper",
        split: str = "train",
        image_size: Tuple[int, int] = (512, 768),
        load_pose: bool = True,
        augment: bool = True
    ):
        """
        Initialize FITMI dataset
        
        Args:
            viton_hd_path: Path to Viton-HD dataset
            dress_code_path: Path to Dress-Code dataset
            category: Garment category ('upper', 'lower', 'dresses')
            split: Dataset split ('train', 'test', 'val')
            image_size: Target image size (width, height)
            load_pose: Whether to load pose maps
            augment: Whether to apply data augmentation
        """
        self.viton_hd_path = Path(viton_hd_path)
        self.dress_code_path = Path(dress_code_path)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.load_pose = load_pose
        self.augment = augment and split == "train"
        
        # Initialize appropriate dataset based on category
        if category == "upper":
            self.dataset = VitonHDDataset(
                viton_hd_path, split, image_size, load_pose, self.augment
            )
        elif category in ["lower", "dresses"]:
            self.dataset = DressCodeDataset(
                dress_code_path, category, split, image_size, load_pose, self.augment
            )
        else:
            raise ValueError(f"Unsupported category: {category}")
        
        print(f"Loaded {len(self.dataset)} samples for category '{category}' from {split} split")
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.dataset[idx]

class VitonHDDataset(Dataset):
    """
    Viton-HD Dataset for upper-body garment try-on
    """
    
    def __init__(
        self,
        data_path: str,
        split: str = "train",
        image_size: Tuple[int, int] = (512, 768),
        load_pose: bool = True,
        augment: bool = True
    ):
        self.data_path = Path(data_path)
        self.split = split
        self.image_size = image_size
        self.load_pose = load_pose
        self.augment = augment
        
        # Load dataset pairs
        self.pairs = self._load_pairs()
        
        # Paths
        self.image_dir = self.data_path / split / "image"
        self.cloth_dir = self.data_path / split / "cloth"
        self.cloth_mask_dir = self.data_path / split / "cloth-mask"
        self.agnostic_dir = self.data_path / split / "agnostic-v3.2"
        self.agnostic_mask_dir = self.data_path / split / "agnostic-mask"
        
        if self.load_pose:
            self.pose_dir = self.data_path / split / "openpose_img"
            self.pose_json_dir = self.data_path / split / "openpose_json"
    
    def _load_pairs(self) -> List[Tuple[str, str]]:
        """Load person-garment pairs"""
        pairs_file = self.data_path / f"{self.split}_pairs.txt"
        
        if not pairs_file.exists():
            # Create pairs if file doesn't exist
            return self._create_pairs()
        
        pairs = []
        with open(pairs_file, 'r') as f:
            for line in f:
                if line.strip():
                    person, garment = line.strip().split('\t')
                    pairs.append((person, garment))
        
        return pairs
    
    def _create_pairs(self) -> List[Tuple[str, str]]:
        """Create person-garment pairs if pairs file doesn't exist"""
        image_dir = self.data_path / self.split / "image"
        cloth_dir = self.data_path / self.split / "cloth"
        
        if not image_dir.exists() or not cloth_dir.exists():
            print(f"Warning: Dataset directories not found for {self.split}")
            return []
        
        person_images = sorted([f.name for f in image_dir.glob("*.jpg")])
        cloth_images = sorted([f.name for f in cloth_dir.glob("*.jpg")])
        
        pairs = []
        for person in person_images:
            # Use same garment name or random pairing
            cloth = person.replace("_0.jpg", "_1.jpg") if "_0.jpg" in person else random.choice(cloth_images)
            pairs.append((person, cloth))
        
        return pairs
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        person_name, cloth_name = self.pairs[idx]
        
        # Load images
        person_image = self._load_image(self.image_dir / person_name)
        cloth_image = self._load_image(self.cloth_dir / cloth_name)
        
        # Load masks
        agnostic_image = self._load_image(self.agnostic_dir / person_name)
        cloth_mask = self._load_mask(self.cloth_mask_dir / cloth_name)
        agnostic_mask = self._load_mask(self.agnostic_mask_dir / person_name)
        
        # Preprocess
        person_tensor = preprocess_person_image(person_image, "upper", self.image_size)
        cloth_tensor = preprocess_garment_image(cloth_image, "upper", self.image_size)
        agnostic_tensor = preprocess_person_image(agnostic_image, "upper", self.image_size)
        
        # Create sample dictionary
        sample = {
            "person_image": person_tensor,
            "cloth_image": cloth_tensor,
            "agnostic_image": agnostic_tensor,
            "cloth_mask": torch.from_numpy(cloth_mask).unsqueeze(0).float(),
            "agnostic_mask": torch.from_numpy(agnostic_mask).unsqueeze(0).float(),
            "person_name": person_name,
            "cloth_name": cloth_name,
            "category": "upper"
        }
        
        # Load pose if required
        if self.load_pose:
            pose_map = self._load_pose(person_name)
            sample["pose_map"] = torch.from_numpy(pose_map).float()
        
        # Apply augmentation
        if self.augment:
            sample = self._augment_sample(sample)
        
        return sample
    
    def _load_image(self, path: Path) -> Image.Image:
        """Load and convert image to RGB"""
        if not path.exists():
            # Return placeholder image
            return Image.new('RGB', self.image_size, (128, 128, 128))
        
        try:
            image = Image.open(path).convert('RGB')
            return image.resize(self.image_size, Image.LANCZOS)
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            return Image.new('RGB', self.image_size, (128, 128, 128))
    
    def _load_mask(self, path: Path) -> np.ndarray:
        """Load mask as binary array"""
        if not path.exists():
            return np.zeros(self.image_size[::-1], dtype=np.float32)
        
        try:
            mask = Image.open(path).convert('L')
            mask = mask.resize(self.image_size, Image.NEAREST)
            mask_array = np.array(mask) / 255.0
            return mask_array.astype(np.float32)
        except Exception as e:
            print(f"Error loading mask {path}: {e}")
            return np.zeros(self.image_size[::-1], dtype=np.float32)
    
    def _load_pose(self, person_name: str) -> np.ndarray:
        """Load pose map from OpenPose"""
        pose_path = self.pose_json_dir / person_name.replace('.jpg', '_keypoints.json')
        
        if not pose_path.exists():
            # Return empty pose map
            return np.zeros((18, self.image_size[1], self.image_size[0]), dtype=np.float32)
        
        try:
            with open(pose_path, 'r') as f:
                pose_data = json.load(f)
            
            # Extract pose keypoints
            pose_map = extract_pose_maps(pose_data, self.image_size)
            return pose_map
        except Exception as e:
            print(f"Error loading pose {pose_path}: {e}")
            return np.zeros((18, self.image_size[1], self.image_size[0]), dtype=np.float32)
    
    def _augment_sample(self, sample: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Apply data augmentation"""
        # Simple augmentation - horizontal flip
        if random.random() > 0.5:
            for key in ["person_image", "cloth_image", "agnostic_image"]:
                if key in sample:
                    sample[key] = torch.flip(sample[key], dims=[2])
            
            for key in ["cloth_mask", "agnostic_mask", "pose_map"]:
                if key in sample:
                    sample[key] = torch.flip(sample[key], dims=[2])
        
        return sample

class DressCodeDataset(Dataset):
    """
    Dress-Code Dataset for lower-body and dress try-on
    """
    
    def __init__(
        self,
        data_path: str,
        category: str = "lower",
        split: str = "train",
        image_size: Tuple[int, int] = (512, 768),
        load_pose: bool = True,
        augment: bool = True
    ):
        self.data_path = Path(data_path)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.load_pose = load_pose
        self.augment = augment
        
        # Validate category
        if category not in ["lower", "dresses"]:
            raise ValueError(f"DressCode dataset only supports 'lower' and 'dresses', got: {category}")
        
        # Load pairs
        self.pairs = self._load_pairs()
        
        # Setup paths
        self.image_dir = self.data_path / category / split / "images"
        self.garment_dir = self.data_path / category / split / "garments"
        
        if self.load_pose:
            self.pose_dir = self.data_path / category / split / "keypoints"
    
    def _load_pairs(self) -> List[Tuple[str, str]]:
        """Load person-garment pairs for Dress-Code"""
        pairs_file = self.data_path / self.category / f"{self.split}_pairs.txt"
        
        if not pairs_file.exists():
            return self._create_pairs()
        
        pairs = []
        with open(pairs_file, 'r') as f:
            for line in f:
                if line.strip():
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        pairs.append((parts[0], parts[1]))
        
        return pairs
    
    def _create_pairs(self) -> List[Tuple[str, str]]:
        """Create pairs if file doesn't exist"""
        image_dir = self.image_dir
        garment_dir = self.garment_dir
        
        if not image_dir.exists() or not garment_dir.exists():
            print(f"Warning: Dataset directories not found for {self.category}/{self.split}")
            return []
        
        person_images = sorted([f.name for f in image_dir.glob("*.jpg")])
        garment_images = sorted([f.name for f in garment_dir.glob("*.jpg")])
        
        pairs = []
        for person in person_images:
            # Random pairing for now
            garment = random.choice(garment_images)
            pairs.append((person, garment))
        
        return pairs
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        person_name, garment_name = self.pairs[idx]
        
        # Load images
        person_image = self._load_image(self.image_dir / person_name)
        garment_image = self._load_image(self.garment_dir / garment_name)
        
        # Preprocess
        person_tensor = preprocess_person_image(person_image, self.category, self.image_size)
        garment_tensor = preprocess_garment_image(garment_image, self.category, self.image_size)
        
        # Create sample
        sample = {
            "person_image": person_tensor,
            "cloth_image": garment_tensor,
            "person_name": person_name,
            "cloth_name": garment_name,
            "category": self.category
        }
        
        # Load pose if required
        if self.load_pose:
            pose_map = self._load_pose(person_name)
            sample["pose_map"] = torch.from_numpy(pose_map).float()
        
        # Apply augmentation
        if self.augment:
            sample = self._augment_sample(sample)
        
        return sample
    
    def _load_image(self, path: Path) -> Image.Image:
        """Load and resize image"""
        if not path.exists():
            return Image.new('RGB', self.image_size, (128, 128, 128))
        
        try:
            image = Image.open(path).convert('RGB')
            return image.resize(self.image_size, Image.LANCZOS)
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            return Image.new('RGB', self.image_size, (128, 128, 128))
    
    def _load_pose(self, person_name: str) -> np.ndarray:
        """Load pose data for Dress-Code"""
        pose_path = self.pose_dir / person_name.replace('.jpg', '_keypoints.json')
        
        if not pose_path.exists():
            return np.zeros((18, self.image_size[1], self.image_size[0]), dtype=np.float32)
        
        try:
            with open(pose_path, 'r') as f:
                pose_data = json.load(f)
            
            pose_map = extract_pose_maps(pose_data, self.image_size)
            return pose_map
        except Exception as e:
            print(f"Error loading pose {pose_path}: {e}")
            return np.zeros((18, self.image_size[1], self.image_size[0]), dtype=np.float32)
    
    def _augment_sample(self, sample: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Apply data augmentation"""
        # Horizontal flip
        if random.random() > 0.5:
            for key in ["person_image", "cloth_image"]:
                if key in sample:
                    sample[key] = torch.flip(sample[key], dims=[2])
            
            if "pose_map" in sample:
                sample["pose_map"] = torch.flip(sample["pose_map"], dims=[2])
        
        return sample

def create_dataloader(
    viton_hd_path: str,
    dress_code_path: str,
    category: str,
    split: str,
    batch_size: int = 4,
    num_workers: int = 4,
    shuffle: bool = None,
    image_size: Tuple[int, int] = (512, 768)
) -> torch.utils.data.DataLoader:
    """
    Create dataloader for FITMI dataset
    
    Args:
        viton_hd_path: Path to Viton-HD dataset
        dress_code_path: Path to Dress-Code dataset
        category: Garment category
        split: Dataset split
        batch_size: Batch size
        num_workers: Number of worker processes
        shuffle: Whether to shuffle data (auto-determined if None)
        image_size: Target image size
    
    Returns:
        DataLoader instance
    """
    if shuffle is None:
        shuffle = split == "train"
    
    dataset = FITMIDataset(
        viton_hd_path=viton_hd_path,
        dress_code_path=dress_code_path,
        category=category,
        split=split,
        image_size=image_size,
        augment=split == "train"
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=split == "train"
    )
    
    return dataloader
